import json

import httpx
import pytest

from grantha_evals import client
from grantha_evals.models import Model

MODEL = Model("m", "id", "http://x", "k")
MESSAGES = [{"role": "user", "content": "q"}]


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(client, "CACHE", tmp_path)


def answer(monkeypatch, content, finish="stop"):
    data = {"choices": [{"message": {"content": content}, "finish_reason": finish}], "usage": {"total_tokens": 1}}
    monkeypatch.setattr(client, "_post", lambda *a: data)


@pytest.mark.parametrize("content,finish,status", [("half", "length", "truncated"), ("<think>never closed", "stop", "empty")])
def test_incomplete_replies_score_empty_and_are_asked_again(monkeypatch, content, finish, status):
    answer(monkeypatch, content, finish)
    first = client.complete(MODEL, MESSAGES)
    assert (first.status, first.answer, first.raw) == (status, "", content)
    answer(monkeypatch, "<think>x</think> done")
    assert client.complete(MODEL, MESSAGES).answer == "done"
    assert client.lookup(MODEL, MESSAGES).usage == {"total_tokens": 1}


@pytest.mark.parametrize("data", [{"error": "x"}, {"choices": []}])
def test_response_without_choices_is_a_failure(monkeypatch, data):
    monkeypatch.setattr(client, "_post", lambda *a: data)
    assert client.complete(MODEL, MESSAGES).status == "failed"


def test_request_failure_stops_at_the_deadline(monkeypatch):
    def refuse(*a, **k):
        raise httpx.ConnectError("no")

    monkeypatch.setattr(httpx, "post", refuse)
    assert client.complete(Model("m", "id", "http://x", "k", max_wait=0.5), MESSAGES).status == "failed"


@pytest.mark.parametrize("ready,sent", [(True, ["hi", "q", "r"]), (False, ["hi"])])
def test_serverless_warms_up_once_and_only_on_a_miss(monkeypatch, ready, sent):
    model = Model("m", "id", f"http://{ready}", "k", serverless=True)
    seen = []

    def post(m, path, body):
        seen.append(body["messages"][0]["content"])
        if not ready:
            raise RuntimeError("cold")
        return {"choices": [{"message": {"content": "a"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(client, "_post", post)
    for q in ("q", "r", "q"):
        client.complete(model, [{"role": "user", "content": q}])
    assert seen == sent
    assert client.params(model, 1)["base_url"] == "runpod-serverless"


def test_old_entries_and_revision(monkeypatch):
    req = client._request(MODEL, MESSAGES, 1024)
    cp = client._cache_path(MODEL, "/chat/completions", req)
    cp.parent.mkdir(parents=True)
    cp.write_text(json.dumps({"text": "old"}))
    assert client.complete(MODEL, MESSAGES).answer == "old"
    assert client.lookup(Model("m", "id", "http://x", "k", revision="2"), MESSAGES) is None
    cp.write_text(json.dumps({"text": ""}))
    answer(monkeypatch, "new")
    assert client.complete(MODEL, MESSAGES).answer == "new"
