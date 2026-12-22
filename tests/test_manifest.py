import json

import pytest

from grantha_evals import cli, manifest, translate
from grantha_evals.sandhi import Item


@pytest.fixture
def corpus(tmp_path):
    for work in translate.PILOT_WORKS:
        path = tmp_path / f"{work}.json"
        path.parent.mkdir(exist_ok=True)
        units = [{"ref": str(n), "scope": "mula", "sanskrit": f"संस्कृतवाक्यम् {n}", "english": f"sentence {n}"} for n in range(3)]
        path.write_text(json.dumps({"units": units}))
    return tmp_path


DATA = [Item(tag, f"शब्द{n}", ("शब्", f"द{n}")) for tag in ("gita", "uoh") for n in range(8)]


def test_manifest_round_trips_without_text(corpus):
    frozen = manifest.build(corpus, DATA)
    assert "शब्द" not in json.dumps(frozen, ensure_ascii=False)
    demos, test = manifest.sandhi_items(DATA, frozen)
    assert [manifest.sandhi_ids(DATA)[id(i)] for i in demos] == frozen["sandhi"]["demo_ids"]
    assert len(test) == len(frozen["sandhi"]["ids"]) == 11
    assert [v["id"] for v in manifest.translate_items(corpus, frozen)] == frozen["translate"]["ids"]


def test_changed_data_is_refused(corpus):
    frozen = manifest.build(corpus, DATA)
    with pytest.raises(SystemExit):
        manifest.sandhi_items(DATA[1:], frozen)


@pytest.mark.parametrize(
    "new,full,kept",
    [
        ({"n": 10, "failed": 0}, True, False),
        ({"n": 10, "failed": 0}, False, True),
        ({"n": 9, "failed": 0}, True, True),
        ({"n": 10, "failed": 1}, True, True),
    ],
)
def test_only_a_full_run_replaces_a_summary(tmp_path, monkeypatch, new, full, kept):
    monkeypatch.setattr(cli, "OUT", tmp_path)
    (tmp_path / "x.json").write_text(json.dumps({"n": 10}))
    cli._save("x", new, item_ids=[], prompt="", request={}, full=full)
    assert (json.loads((tmp_path / "x.json").read_text()) == {"n": 10}) is kept
    assert (tmp_path / "partial" / "x.json").exists() is kept


def test_a_comparison_of_fewer_models_is_partial(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "OUT", tmp_path)
    (tmp_path / "r.json").write_text(json.dumps({"n": 5, "models": {"a": {}, "b": {}}}))
    assert cli._destination("r", {"n": 5, "models": {"a": {}}}, [], True) == tmp_path / "partial"


def test_a_failed_run_is_partial_even_with_nothing_to_replace(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "OUT", tmp_path)
    assert cli._destination("x", {"n": 10, "failed": 10}, [], True) == tmp_path / "partial"


def judged(scored, failed=0):
    mode = {"scored": scored, "failed": failed}
    return {"judge": "j", "n": 3, "c": {"translations": {"failed": 0}, "without_commentary": mode, "with_commentary": mode}}


def planted(n):
    mode = {"n_clean": n, "n_planted": n, "failed": 0}
    return {"model": "j", "without_commentary": mode, "with_commentary": mode}


@pytest.mark.parametrize(
    "name,old,new,ids,dest",
    [
        ("judge_candidates_j", judged(3), judged(3), ["a", "b"], "."),
        ("judge_candidates_j", judged(3), judged(2), ["a", "b"], "partial"),
        ("judge_candidates_j", judged(3), judged(3, failed=1), ["a", "b"], "partial"),
        ("judge_candidates_j", judged(3), judged(3), ["a", "c"], "partial"),
        ("judge_j", planted(3), planted(2), ["a", "b"], "partial"),
        ("judge_j", planted(3), planted(3), ["a", "b"], "."),
    ],
)
def test_judge_outputs_need_the_same_items_and_coverage(tmp_path, monkeypatch, name, old, new, ids, dest):
    monkeypatch.setattr(cli, "OUT", tmp_path)
    (tmp_path / f"{name}.json").write_text(json.dumps(old))
    (tmp_path / f"{name}.meta.json").write_text(json.dumps({"item_ids": ["a", "b"]}))
    assert cli._destination(name, new, ids, True) == tmp_path / dest
