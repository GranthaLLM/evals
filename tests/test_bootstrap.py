from grantha_evals import bootstrap, report, sandhi
from grantha_evals.sandhi import Item


def mean(values):
    return lambda idx: sum(values[i] for i in idx) / len(idx)


def test_cluster_interval_is_wider_when_clusters_differ():
    groups = ["a"] * 50 + ["b"] * 50
    scorers = {"x": mean([1] * 50 + [0] * 50), "y": mean([0] * 100)}
    out = bootstrap.compare(scorers, groups, key="s", cluster="work", digits=2)
    x = out["models"]["x"]
    assert x["ci95_by_work"] == [0, 1] and 0.3 < x["ci95"][0] < x["ci95"][1] < 0.7
    pair = out["pairwise"]["x - y"]
    assert pair["separable"] and not pair["separable_by_work"]


def test_translation_report_carries_the_copy_baseline():
    items = [{"sanskrit": "धर्मः", "english": "the law", "work": w} for w in ("a", "b")]
    out = report.compare(items, {"m": ["the law", "the law"]})
    assert out["models"]["m"]["chrf++"] == 100
    assert out["baselines"]["copy-input"]["chrf++"] == 0


def test_sandhi_report_pairs_models_against_no_split():
    # made-up words: SandhiKosh rows must not be committed
    items = [Item("gita", "पफेष", ("पफ", "इष"))] * 3
    out = sandhi.compare(items, {"good": [("पफ", "इष")] * 3, "bad": [("पफेष",)] * 3})
    assert out["f1"]["pairwise"]["bad - good"] == {"diff": -1, "ci95": [-1, -1], "separable": True, "ci95_by_tag": [-1, -1], "separable_by_tag": True}
    assert out["baselines"]["no-split"]["exact"]["exact"] == 0
