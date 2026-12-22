"""Sandhi splitting on SandhiKosh (Bhardwaj et al., LREC 2018), prompted as a generation task."""
import random
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import bootstrap

SHEETS = [
    ("Astaadhyaayii Corpus.xls", None, "ashtadhyayi"),
    ("Bhagvad_Gita Corpus.xls", None, "gita"),
    ("Rule-based Corpus and Literature Corpus.xls", "Internal", "internal"),
    ("Rule-based Corpus and Literature Corpus.xls", "External", "external"),
    ("Rule-based Corpus and Literature Corpus.xls", "Literature", "literature"),
    ("UoH_Corpus.xls", None, "uoh"),
]
SHOTS = 5
SEED = 0


@dataclass(frozen=True)
class Item:
    tag: str
    word: str
    parts: tuple[str, ...]


def _norm(s):
    return unicodedata.normalize("NFC", s).strip()


def load(data_dir):
    items = []
    for f, sheet, tag in SHEETS:
        df = pd.read_excel(Path(data_dir) / f, sheet_name=sheet or 0, header=None, engine="xlrd")
        for _, r in df.iterrows():
            w, sp = r.get(1), r.get(2)
            if not isinstance(w, str) or not isinstance(sp, str) or "+" not in sp:
                continue
            w, parts = _norm(w), tuple(_norm(c) for c in sp.split("+"))
            if " " in w or len(w) < 3 or len(parts) < 2 or any(not c for c in parts):
                continue
            items.append(Item(tag, w, parts))
    return items


def split_demos_and_test(items, per_tag, seed=SEED):
    rng = random.Random(seed)
    pool = [i for i in items if i.tag == "uoh"]
    demos = rng.sample(pool, SHOTS)
    held = set(demos)
    by_tag = defaultdict(list)
    for i in items:
        if i not in held:
            by_tag[i.tag].append(i)
    test = []
    for tag in sorted(by_tag):
        xs = by_tag[tag]
        test += rng.sample(xs, min(per_tag, len(xs)))
    return demos, test


def prompt(demos, word):
    shots = "\n".join(f"{d.word} => {' + '.join(d.parts)}" for d in demos)
    return [
        {
            "role": "user",
            "content": "Split each Sanskrit word at its sandhi and compound junctions into its component words "
            "in unjoined Devanagari, separated by ' + '. Answer with the split only.\n\n"
            f"{shots}\n{word} =>",
        }
    ]


def parse(reply):
    line = _norm(reply.splitlines()[0]) if reply.strip() else ""
    line = line.split("=>")[-1]
    return tuple(c for c in (_norm(c) for c in line.split("+")) if c)


def _lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def cuts(word, parts):
    """Surface offsets of the junctions, ported from `junctions` in the tokenizer's tools/align.py.

    Sandhi can turn the next part's initial independent vowel into a matra, so each part is realigned
    after skipping up to 2 of its leading letters and up to 3 surface letters."""
    parts = list(parts)
    pos, out = 0, set()
    for i in range(len(parts) - 1):
        # read through `parts`: the previous step may have stripped this part's initial
        j = pos + _lcp(word[pos:], parts[i])
        n = parts[i + 1]
        best = (0, 0, 0)
        for d in range(4):
            for s in range(min(3, len(n))):
                m = _lcp(word[j + d :], n[s:])
                if m > best[0]:
                    best = (m, d, s)
        m, d, s = best
        if m < min(2, max(len(n) - s, 1)):
            d, s = 0, 0
        parts[i + 1] = n[s:]
        if 0 < j < len(word):
            out.add(j)
        pos = j + d
    return out


def score_one(item, pred):
    """Exact component match plus boundary tp/fp/fn. A gold cut counts as found within one letter, as in the tokenizer eval."""
    gold, got = cuts(item.word, item.parts), cuts(item.word, pred) if len(pred) > 1 else set()
    found = {g for g in gold if g in got or g + 1 in got}
    near = gold | {g + 1 for g in gold}
    return {
        "exact": pred == item.parts,
        "tp": len(found),
        "fn": len(gold) - len(found),
        "fp": len([c for c in got if c not in near]),
    }


def _prf(rows):
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def _exact(rows):
    return sum(r["exact"] for r in rows) / len(rows)


def aggregate(rows):
    def summary(rs):
        p, r, f1 = _prf(rs)
        return {"n": len(rs), "exact": round(_exact(rs), 4), "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

    by = defaultdict(list)
    for r in rows:
        by[r["tag"]].append(r)
    return {"all": summary(rows), **{t: summary(v) for t, v in sorted(by.items())}}


def compare(items, preds):
    """Boundary F1 and exact match per model over `items` with paired differences, next to never splitting.

    The clusters are the SandhiKosh sheets (tags), since its rows carry no finer source."""
    groups = [i.tag for i in items]
    measures = {"f1": lambda rs: _prf(rs)[2], "exact": _exact}

    def intervals(by_model):
        rows = {m: [score_one(i, p) for i, p in zip(items, ps)] for m, ps in by_model.items()}
        return {
            key: bootstrap.compare({m: lambda idx, rs=rs, measure=measure: measure([rs[i] for i in idx]) for m, rs in rows.items()}, groups, key=key, cluster="tag", digits=4)
            for key, measure in measures.items()
        }

    baseline = intervals({"no-split": [(i.word,) for i in items]})
    return {"n": len(items), "models": {m: {} for m in preds}, **intervals(preds), "baselines": {"no-split": {k: v["models"]["no-split"] for k, v in baseline.items()}}}
