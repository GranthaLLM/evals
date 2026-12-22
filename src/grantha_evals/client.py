import hashlib
import json
import os
import random
import re
import sys
import tempfile
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass

import httpx

from .models import ROOT, Model

CACHE = ROOT / "cache"
THINK = re.compile(r"<(think|thought)>.*?(</\1>|\Z)", re.S)
INCOMPLETE = {"length", "content_filter", "error"}
# total seconds one request may spend across retries
MAX_WAIT = 900
RETRY_AFTER = re.compile(r"try again in ([\d.]+)s")


@dataclass(frozen=True)
class Reply:
    """One attempt at a request. Only an "ok" reply counts as completed; the others are asked again on the next run."""

    text: str = ""
    finish_reason: str | None = None
    usage: dict | None = None
    raw: str = ""
    error: str | None = None

    @property
    def status(self):
        if self.error:
            return "failed"
        if self.finish_reason in INCOMPLETE:
            return "truncated"
        return "ok" if self.text else "empty"

    @property
    def answer(self):
        """The text to score: anything not completed scores as empty."""
        return self.text if self.status == "ok" else ""


def tally(statuses):
    counts = Counter(statuses)
    return {s: counts[s] for s in ("failed", "truncated", "empty")}


def _post(model, path, body):
    deadline = time.monotonic() + model.max_wait
    delay = 2.0
    while True:
        wait = delay
        try:
            r = httpx.post(
                model.base_url + path,
                json=body,
                headers={"Authorization": f"Bearer {model.key}"},
                timeout=min(model.timeout, deadline - time.monotonic()),
            )
        except httpx.TransportError as e:
            error = repr(e)
        else:
            if r.status_code == 200:
                return r.json()
            error = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code not in (408, 429) and r.status_code < 500:
                raise RuntimeError(error)
            if hint := RETRY_AFTER.search(r.text):
                wait = float(hint.group(1)) + 1
        if time.monotonic() + wait >= deadline:
            raise RuntimeError(f"gave up after {model.max_wait}s of retries: {error}")
        time.sleep(wait)
        delay = min(delay * 2, 60)


def _request(model: Model, messages, max_tokens):
    sampling = {} if model.pinned else {"temperature": 0, "max_tokens": max(max_tokens, model.min_tokens)}
    return {"model": model.id, "messages": messages, **sampling, **model.extra}


def params(model: Model, max_tokens):
    """The resolved request without its messages, for run metadata."""
    req = _request(model, [], max_tokens)
    del req["messages"]
    # run metadata is committed, and an endpoint id means nothing to anyone else
    base_url = "runpod-serverless" if model.serverless else model.base_url
    return {"base_url": base_url, "revision": model.revision, **req}


def _cache_path(model: Model, path, req, repeat=0):
    revision = [model.revision] if model.revision else []
    rerun = [{"repeat": repeat}] if repeat else []
    key = [model.base_url, path, req, *revision, *rerun]
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return CACHE / digest[:2] / f"{digest}.json"


def _read(cp):
    return Reply(**json.loads(cp.read_text())) if cp.exists() else None


def _write(cp, reply):
    cp.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=cp.parent, suffix=".tmp", delete=False) as f:
        json.dump(asdict(reply), f, ensure_ascii=False)
    os.replace(f.name, cp)


def _parse(data):
    try:
        choice = data["choices"][0]
        raw = choice["message"].get("content") or ""
    except (KeyError, IndexError, TypeError, AttributeError):
        body = json.dumps(data, ensure_ascii=False)
        return Reply(error=f"no choices: {body[:300]}", raw=body)
    return Reply(THINK.sub("", raw).strip(), choice.get("finish_reason"), data.get("usage"), raw)


_warming = threading.Lock()
# base_url to why it never became ready, None once it has answered
_warmed = {}


def _warm_up(model):
    """Blocks until a scale-to-zero endpoint answers, so that a cold worker is sent one job, not the whole batch.

    Called only on a cache miss: a fully cached run must not start a worker."""
    with _warming:
        if model.base_url not in _warmed:
            print(f"{model.name}: waiting for a worker", file=sys.stderr)
            try:
                hello = _request(model, [{"role": "user", "content": "hi"}], 1)
                _warmed[model.base_url] = _parse(_post(model, "/chat/completions", hello)).error
            except (RuntimeError, httpx.HTTPError, ValueError) as e:
                _warmed[model.base_url] = str(e)
        if error := _warmed[model.base_url]:
            raise RuntimeError(f"endpoint not ready: {error}")


def lookup(model: Model, messages, max_tokens=1024):
    """The stored attempt for this request, or None if it was never tried."""
    return _read(_cache_path(model, "/chat/completions", _request(model, messages, max_tokens)))


def complete(model: Model, messages, max_tokens=1024, repeat=0):
    """Greedy completion, cached on disk by request so reruns cost nothing. A bad request is a failed Reply, not an exception.

    A non-zero `repeat` asks the same request afresh, to measure run-to-run variation."""
    req = _request(model, messages, max_tokens)
    path = "/chat/completions"
    cp = _cache_path(model, path, req, repeat)
    hit = _read(cp)
    if hit and hit.status == "ok":
        return hit
    try:
        if model.serverless:
            _warm_up(model)
        reply = _parse(_post(model, path, req))
    except (RuntimeError, httpx.HTTPError, ValueError) as e:
        reply = Reply(error=str(e))
    if reply.error:
        print(f"{model.name}: {reply.error}", file=sys.stderr)
    _write(cp, reply)
    return reply
