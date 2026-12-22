"""Re-score replies cached by an earlier revision, offline: nothing here can send a request or read an API key.

    python tools/rescore_cache.py origin/pc

The revision holds cache/ and the models.toml its entries were keyed with. A summary in results/ is replaced only
when the cache covers at least as many items as it did."""
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path

import httpx

from grantha_evals import cli, client, manifest, report, sandhi, translate
from grantha_evals.models import ROOT, Model


def _no_network(*args, **kwargs):
    raise RuntimeError("rescoring is offline: a request was attempted")


httpx.Client.send = httpx.AsyncClient.send = _no_network


def _git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, check=True).stdout


def _models(toml):
    """The revision's models, without keys: only their cache keys are needed."""
    cfg = tomllib.loads(toml)
    for entry in cfg["model"]:
        m = {**cfg["defaults"], **entry}
        yield Model(m["name"], m["id"], m["base_url"], "", m.get("extra", {}), m.get("pinned", False), m.get("min_tokens", 0), m.get("revision"))


def _cached(model, messages, max_tokens):
    """The old entry with today's reasoning filter applied, which also drops a thought that never closed."""
    reply = client.lookup(model, messages, max_tokens)
    return None if reply is None else client.Reply(client.THINK.sub("", reply.text).strip(), reply.finish_reason)


def _old_summary(name):
    path = cli.OUT / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def _sandhi(model, data, source):
    """Returns (items, replies) for the sample the stored summary was run on."""
    name = f"sandhi_{model.name}"
    old = _old_summary(name)
    per_tag = old["per_tag"] if old else manifest.PER_TAG
    demos, test = sandhi.split_demos_and_test(data, per_tag)
    found = [(i, _cached(model, sandhi.prompt(demos, i.word), cli.SANDHI_TOKENS)) for i in test]
    found = [(i, r) for i, r in found if r is not None]
    print(f"{name}: {len(found)}/{len(test)} cached")
    if found and len(found) >= (old["all"]["n"] if old else len(test)):
        rows = [cli.sandhi_row(i, r) for i, r in found]
        summary = {**cli.sandhi_summary(model.name, per_tag, rows), **source["mark"]}
        print(f"  f1 {old['all']['f1'] if old else None} -> {summary['all']['f1']}, exact {summary['all']['exact']}")
        provenance = cli._sandhi_provenance(data, demos, [i for i, _ in found])
        # the stored sample is the one being replaced, whether or not it is the manifest's
        cli._save(name, summary, **{**provenance, "full": True, "extra": {**provenance["extra"], **source["mark"]}}, request=client.params(model, cli.SANDHI_TOKENS), rows=rows)
    return {i: r for i, r in found}


def _translate(model, verses, source):
    name = f"translate_{model.name}"
    old = _old_summary(name)
    found = [(v, _cached(model, translate.prompt(v["sanskrit"]), cli.TRANSLATE_TOKENS)) for v in verses]
    hit = [(v, r) for v, r in found if r is not None]
    if not hit:
        print(f"{name}: nothing cached")
        return {}
    items, replies = map(list, zip(*hit))
    summary = cli.translate_summary(model.name, manifest.PER_WORK, items, replies)
    print(f"{name}: {len(hit)}/{len(verses)} cached, stored n={old and old['n']}")
    # the old client did not cache empty replies: if scoring the gaps as empty gives the stored score, that run is this one
    filled = cli.translate_summary(model.name, manifest.PER_WORK, verses, [r or client.Reply() for _, r in found])
    if old and old["n"] == len(verses) and filled["chrf++"] == old["chrf++"]:
        print(f"  reproduces the stored chrF++ {old['chrf++']}, left as it is")
        return {v["id"]: r or client.Reply() for v, r in found}
    if not old or len(hit) >= old["n"]:
        summary |= {"missing": len(verses) - len(hit), **source["mark"]}
        print(f"  chrF++ {old and old['chrf++']} -> {summary['chrf++']}")
        cli._save(name, summary, item_ids=[i["id"] for i in items], prompt=translate.prompt("{sanskrit}"), request=client.params(model, cli.TRANSLATE_TOKENS), full=True, corpus=cli.DEFAULT_CORPUS, extra=source["mark"])
    return {v["id"]: r for v, r in hit}


def _sandhi_report(data, replies, request, source):
    """Paired intervals for the models whose cache covers the whole frozen sample."""
    demos, test = manifest.sandhi_items(data)
    full = {m: r for m, r in replies.items() if all(i in r for i in test)}
    out = {**sandhi.compare(test, {m: [sandhi.parse(r[i].answer) for i in test] for m, r in full.items()}), **source["mark"]}
    provenance = cli._sandhi_provenance(data, demos, test)
    provenance["extra"] |= source["mark"]
    cli._save("sandhi_report", out, **provenance, request={m: request[m] for m in full})
    print(json.dumps(out, indent=1))


def _translate_report(verses, replies, request, source):
    """Its own file: translate_report.json also compares a model whose replies are not in this cache."""
    full = {m: r for m, r in replies.items() if len(r) >= 0.9 * len(verses)}
    shared = [v for v in verses if all(v["id"] in r for r in full.values())]
    out = {**report.compare(shared, {m: [r[v["id"]].answer for v in shared] for m, r in full.items()}), **source["mark"]}
    name = "translate_report_" + "_".join(sorted(full))
    cli._save(name, out, item_ids=[v["id"] for v in shared], prompt=translate.prompt("{sanskrit}"), request={m: request[m] for m in full}, full=True, corpus=cli.DEFAULT_CORPUS, extra=source["mark"])
    print(name, json.dumps(out, indent=1))


def main(rev):
    source = {"mark": {"rescored_from_cache": _git("rev-parse", rev).decode().strip()}}
    data = sandhi.load(cli.DEFAULT_SANDHIKOSH)
    verses = manifest.translate_items(cli.DEFAULT_CORPUS)
    sandhi_replies, translate_replies, sandhi_request, translate_request = {}, {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(_git("archive", rev, "cache"))) as tar:
            tar.extractall(tmp, filter="data")
        client.CACHE = Path(tmp) / "cache"
        for model in _models(_git("show", f"{rev}:models.toml").decode()):
            sandhi_replies[model.name] = _sandhi(model, data, source)
            translate_replies[model.name] = _translate(model, verses, source)
            sandhi_request[model.name] = client.params(model, cli.SANDHI_TOKENS)
            translate_request[model.name] = client.params(model, cli.TRANSLATE_TOKENS)
    _sandhi_report(data, sandhi_replies, sandhi_request, source)
    _translate_report(verses, translate_replies, translate_request, source)


if __name__ == "__main__":
    main(sys.argv[1])
