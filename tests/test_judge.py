import pytest

from grantha_evals import judge


def test_parse_normalises_severity_case():
    assert judge.penalty(judge.parse('{"errors": [{"severity": " Major "}]}')) == 5


@pytest.mark.parametrize("reply", ["", "{}", '{"errors": null}', '{"errors": {}}', '{"errors": ["x"]}', '{"errors": [{"severity": "severe"}]}'])
def test_malformed_replies_are_unparsed(reply):
    assert judge.parse(reply) is None


@pytest.mark.parametrize("status,penalty,outcome", [("failed", None, "failed"), ("empty", 25, "ok")])
def test_only_a_models_own_missing_translation_is_an_omission(status, penalty, outcome):
    row = judge.run(None, {"id": 1, "english": "", "translation_status": status}, False)
    assert (row["penalty"], row["status"]) == (penalty, outcome)


def test_compare_uses_common_items():
    out = judge.compare({
        "a": [{"id": 1, "penalty": 1}, {"id": 2, "penalty": 25}],
        "b": [{"id": 1, "penalty": 5}, {"id": 2, "penalty": None}],
    })
    assert (out["a"]["mean_penalty"], out["b"]["mean_penalty"], out["b"]["unparsed"]) == (1, 5, 1)
