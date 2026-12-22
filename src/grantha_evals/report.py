"""Bootstrap confidence intervals for chrF++ and paired model differences over the same verses."""
from sacrebleu.metrics import CHRF

from . import bootstrap, models, translate
from .client import lookup, tally


def _scorer(hyps, refs):
    """Corpus chrF++ of any subset of verses, from per-verse statistics computed once."""
    metric = CHRF(word_order=2)
    stats = metric._extract_corpus_statistics(hyps, [refs])

    def score(idx):
        total = [sum(col) for col in zip(*(stats[i] for i in idx))]
        return metric._compute_score_from_stats(total).score

    return score


def load(model, items):
    """Attempts from the response cache, so a partial run can be reported while it is still going."""
    m = models.load(model)
    replies = ((i["id"], lookup(m, translate.prompt(i["sanskrit"]))) for i in items)
    return {id_: reply for id_, reply in replies if reply is not None}


def common(names, items):
    """The items every model has attempted; failed attempts stay in and score as empty."""
    data = {m: load(m, items) for m in names}
    by_id = {i["id"]: i for i in items}
    shared = [by_id[i] for i in sorted(set.intersection(*(set(d) for d in data.values())))]
    return shared, {m: [data[m][i["id"]] for i in shared] for m in names}


def compare(items, hyps):
    """chrF++ per model over `items` with paired differences, next to copying the Sanskrit through untranslated."""
    refs = [i["english"] for i in items]
    groups = [i["work"] for i in items]
    how = {"key": "chrf++", "cluster": "work", "digits": 2}
    out = bootstrap.compare({m: _scorer(h, refs) for m, h in hyps.items()}, groups, **how)
    copy = _scorer([i["sanskrit"] for i in items], refs)
    return {"n": len(items), **out, "baselines": bootstrap.compare({"copy-input": copy}, groups, **how)["models"]}


def report(names, items):
    shared, replies = common(names, items)
    out = compare(shared, {m: [r.answer for r in replies[m]] for m in names})
    for m in names:
        out["models"][m].update(tally(r.status for r in replies[m]))
    return out, [i["id"] for i in shared]
