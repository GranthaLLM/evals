"""Semantic similarity between a model translation and the English reference, English against English on CPU."""
import numpy as np
from fastembed import TextEmbedding

from . import bootstrap
from .client import tally
from .report import common

EMBEDDER = "BAAI/bge-base-en-v1.5"


def _cosines(pairs):
    embed = TextEmbedding(EMBEDDER)
    hyp = np.array(list(embed.embed([h for h, _ in pairs])))
    ref = np.array(list(embed.embed([r for _, r in pairs])))
    cos = (hyp * ref).sum(1) / (np.linalg.norm(hyp, axis=1) * np.linalg.norm(ref, axis=1))
    # an empty string still embeds to a vector, so score missing translations explicitly
    return np.where([bool(h) for h, _ in pairs], cos, 0.0)


def report(names, items):
    shared, replies = common(names, items)
    sims = {m: _cosines([(r.answer, i["english"]) for r, i in zip(replies[m], shared)]) for m in names}
    scorers = {m: lambda idx, v=v: v[list(idx)].mean() for m, v in sims.items()}
    out = bootstrap.compare(scorers, [i["work"] for i in shared], key="cosine", cluster="work", digits=4)
    for m in names:
        out["models"][m].update(tally(r.status for r in replies[m]))
    return {"embedder": EMBEDDER, "n": len(shared), **out}, [i["id"] for i in shared]
