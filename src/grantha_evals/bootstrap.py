"""Paired bootstrap intervals over the same items, resampling single items and whole clusters."""
import random

RESAMPLES = 1000


def _item_draws(n, seed):
    rng = random.Random(seed)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(RESAMPLES)]


def _cluster_draws(groups, seed):
    """Each draw resamples the clusters with replacement and keeps every item of a drawn cluster."""
    rng = random.Random(seed)
    members = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    clusters = list(members.values())
    return [[i for _ in clusters for i in clusters[rng.randrange(len(clusters))]] for _ in range(RESAMPLES)]


def _interval(values):
    """Unrounded 95% percentile interval."""
    v = sorted(values)
    return float(v[int(0.025 * len(v))]), float(v[int(0.975 * len(v)) - 1])


def _rounded(xs, digits):
    return [round(x, digits) for x in xs]


def compare(scorers, groups, *, key, cluster, digits, seed=0):
    """`scorers` maps a name to a function from item indices to a score; `groups` is the cluster of each item."""
    n = len(groups)
    draws = {"": _item_draws(n, seed), f"_by_{cluster}": _cluster_draws(groups, seed)}
    point = {m: float(score(range(n))) for m, score in scorers.items()}
    sampled = {(m, s): [score(x) for x in d] for m, score in scorers.items() for s, d in draws.items()}
    models = {m: {key: round(point[m], digits), **{f"ci95{s}": _rounded(_interval(sampled[m, s]), digits) for s in draws}} for m in scorers}
    pairwise = {}
    for a in scorers:
        for b in scorers:
            if a < b:
                row = {"diff": round(point[a] - point[b], digits)}
                for s in draws:
                    lo, hi = _interval([x - y for x, y in zip(sampled[a, s], sampled[b, s])])
                    row[f"ci95{s}"] = _rounded((lo, hi), digits)
                    row[f"separable{s}"] = lo > 0 or hi < 0
                pairwise[f"{a} - {b}"] = row
    return {"models": models, "pairwise": pairwise}
