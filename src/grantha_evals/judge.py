"""GEMBA-MQM style judge: the model lists translation errors with a category and severity, and the score is the MQM penalty."""
import json
import re

from .client import complete

WEIGHTS = {"minor": 1, "major": 5, "critical": 25}
CATEGORIES = "accuracy, omission, addition, terminology, fluency, other"
COMMENTARY_CHARS = 8000
MAX_TOKENS = 1500
SYSTEM = (
    "You are a strict annotator of Sanskrit to English translation quality, following the MQM framework. "
    "Find every error in the English translation of the Sanskrit source. For each error give the offending English span, "
    f"a category ({CATEGORIES}), and a severity: minor (small flaw), major (changes or loses meaning), "
    "critical (wrong or unrelated content, or a substantial part of the source left untranslated; omission of that kind is always critical). "
    'Reply with JSON only: {"errors": [{"span": "...", "category": "...", "severity": "..."}]}. '
    'If the translation is correct reply {"errors": []}.'
)


def prompt(item, with_commentary):
    parts = [f"Sanskrit source:\n{item['sanskrit']}"]
    if with_commentary:
        parts.append(
            "Traditional commentary on this passage (Bhashya, then Dipika, in IAST); use it to decide what the source means:\n"
            + (item["gretil_bhashya_iast"] + "\n" + item["dipika_iast"])[:COMMENTARY_CHARS]
        )
    parts.append(f"English translation to judge:\n{item['english']}")
    return [{"role": "user", "content": SYSTEM + "\n\n" + "\n\n".join(parts)}]


def parse(reply):
    m = re.search(r"\{.*\}", reply, re.S)
    if not m:
        return None
    try:
        errors = json.loads(m.group(0))["errors"]
        out = [{**e, "severity": e["severity"].strip().lower()} for e in errors]
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return None
    if not isinstance(errors, list) or any(e["severity"] not in WEIGHTS for e in out):
        return None
    return out


def penalty(errors):
    return sum(WEIGHTS[e["severity"]] for e in errors)


def mqm(pen):
    """MQM on [0, 100] computed from the error spans, as in MITRA-Swarm (arXiv 2611.14675)."""
    return max(0, 100 - pen)


def require_independent(judge_model, candidates):
    """LLM judges favour their own family's output, so such a pairing is refused."""
    if same := [c.name for c in candidates if c.family == judge_model.family]:
        raise SystemExit(f"judge {judge_model.name} is of the {judge_model.family!r} family, like {', '.join(same)}: pick another judge")


def noise_floor(first, second):
    """How far two runs of the same system differ, per candidate, over the items parsed in both. A gap between
    candidates' mean MQM no larger than `diff_of_means` is not distinguishable from rerunning one of them;
    `mean_abs_diff` is the per-item spread, on a different scale from such a gap."""
    out = {}
    for cand, rows in first.items():
        again = {r["id"]: r["penalty"] for r in second[cand] if r["penalty"] is not None}
        pairs = [(mqm(r["penalty"]), mqm(again[r["id"]])) for r in rows if r["penalty"] is not None and r["id"] in again]
        out[cand] = {
            "n": len(pairs),
            "mean_abs_diff": round(sum(abs(a - b) for a, b in pairs) / len(pairs), 2) if pairs else None,
            "diff_of_means": round(abs(sum(a - b for a, b in pairs)) / len(pairs), 2) if pairs else None,
        }
    return out


def run(model, item, with_commentary, repeat=0):
    if item.get("translation_status") == "failed":
        # the request never produced a translation, which says nothing about the model
        errors, status = None, "failed"
    elif item["english"]:
        reply = complete(model, prompt(item, with_commentary), max_tokens=MAX_TOKENS, repeat=repeat)
        errors, status = parse(reply.answer), reply.status
    else:
        # nothing to judge: a missing translation is a critical omission by definition
        errors, status = [{"category": "omission", "severity": "critical"}], "ok"
    return {"id": item["id"], "status": status, "errors": errors, "penalty": None if errors is None else penalty(errors)}


def planted_check(rows, key):
    """Does the judge separate clean translations from planted errors? Uses the labelled planted-error set."""
    clean = [r["penalty"] for r in rows if key[r["id"]]["planted"].startswith("clean") and r["penalty"] is not None]
    bad = [r["penalty"] for r in rows if not key[r["id"]]["planted"].startswith("clean") and r["penalty"] is not None]
    wins = sum((b > c) + 0.5 * (b == c) for b in bad for c in clean)
    return {
        "n_clean": len(clean),
        "n_planted": len(bad),
        "mean_penalty_clean": round(sum(clean) / max(len(clean), 1), 2),
        "mean_penalty_planted": round(sum(bad) / max(len(bad), 1), 2),
        "auc": round(wins / max(len(clean) * len(bad), 1), 3),
        "unparsed": sum(r["penalty"] is None for r in rows),
    }


def compare(rows_by_candidate):
    """Mean penalty per candidate over only the items the judge parsed for every candidate."""
    parsed = [{r["id"] for r in rows if r["penalty"] is not None} for rows in rows_by_candidate.values()]
    common = set.intersection(*parsed)
    out = {}
    for cand, rows in rows_by_candidate.items():
        pens = [r["penalty"] for r in rows if r["id"] in common]
        out[cand] = {
            "mean_penalty": round(sum(pens) / len(pens), 2) if pens else None,
            "mean_mqm": round(sum(map(mqm, pens)) / len(pens), 2) if pens else None,
            "scored": len(pens),
            "unparsed": sum(r["penalty"] is None for r in rows),
            "per_item": {r["id"]: r["penalty"] for r in rows},
        }
    return out


def candidate_items(pilot, n, seed=0):
    """Pilot sutras that carry commentary and a short enough source to translate in one call."""
    import random

    pool = [
        u for u in pilot
        if u["ref"][0].isdigit() and 200 < len(u["sanskrit"]) < 1500 and 1500 < len(u["dipika_iast"]) < 9000
    ]
    return [{**u, "id": u["ref"]} for u in random.Random(seed).sample(pool, min(n, len(pool)))]
