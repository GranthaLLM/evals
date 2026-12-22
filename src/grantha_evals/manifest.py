"""The frozen item set every model is scored on by default. It holds ids and digests only: SandhiKosh text is not redistributed."""
import hashlib
import json
import subprocess
from collections import Counter

from . import sandhi, translate
from .models import ROOT

PATH = ROOT / "manifest.json"
PER_WORK = 150
PER_TAG = 100
EVERY_UNIT = 10**9


def commit(repo):
    git = subprocess.run(["git", "-C", str(repo), "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"], capture_output=True, text=True)
    return git.stdout.strip() or None


def _digest(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()


def _translate_digest(items):
    return _digest([[i["sanskrit"], i["english"]] for i in items])


def _sandhi_digest(items):
    return _digest([[i.tag, i.word, list(i.parts)] for i in items])


def sandhi_ids(data):
    """`tag:n` per loaded item, keyed by object identity because the sheets repeat rows."""
    seen, out = Counter(), {}
    for item in data:
        out[id(item)] = f"{item.tag}:{seen[item.tag]}"
        seen[item.tag] += 1
    return out


def build(corpus, data):
    verses = translate.select(corpus, translate.PILOT_WORKS, PER_WORK)
    demos, test = sandhi.split_demos_and_test(data, PER_TAG)
    ids = sandhi_ids(data)
    return {
        "corpus_commit": commit(corpus),
        "translate": {"per_work": PER_WORK, "sha256": _translate_digest(verses), "ids": [v["id"] for v in verses]},
        "sandhi": {
            "per_tag": PER_TAG,
            "seed": sandhi.SEED,
            "sha256": _sandhi_digest(demos + test),
            "demo_ids": [ids[id(i)] for i in demos],
            "ids": [ids[id(i)] for i in test],
        },
    }


def load():
    return json.loads(PATH.read_text())


def translate_items(corpus, manifest=None):
    frozen = (manifest or load())["translate"]
    pool = {i["id"]: i for i in translate.select(corpus, translate.PILOT_WORKS, EVERY_UNIT)}
    items = [pool[i] for i in frozen["ids"] if i in pool]
    if _translate_digest(items) != frozen["sha256"]:
        raise SystemExit(f"corpus at {corpus} does not match {PATH.name}: its verses changed since the manifest was frozen")
    return items


def sandhi_items(data, manifest=None):
    """The frozen (demos, test) picked out of the loaded SandhiKosh."""
    frozen = (manifest or load())["sandhi"]
    ids = sandhi_ids(data)
    pool = {ids[id(i)]: i for i in data}
    demos = [pool[i] for i in frozen["demo_ids"] if i in pool]
    test = [pool[i] for i in frozen["ids"] if i in pool]
    if _sandhi_digest(demos + test) != frozen["sha256"]:
        raise SystemExit(f"SandhiKosh data does not match {PATH.name}: its rows changed since the manifest was frozen")
    return demos, test
