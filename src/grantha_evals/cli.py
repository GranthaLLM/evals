import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from . import byt5, estimate, judge, manifest, metrics, mitrasamgraha, models, report, retrieval, sandhi, similarity, translate
from .client import Reply, complete, lookup, params, tally
from .models import ROOT

DEFAULT_CORPUS = ROOT.parent / "corpus"
DEFAULT_SANDHIKOSH = ROOT.parent / "tokenizer" / "data" / "SandhiKosh"
OUT = ROOT / "results"
SANDHI_TOKENS = 48
TRANSLATE_TOKENS = 1024
CANDIDATE_TOKENS = 1500
CANDIDATE_ITEMS = 30
# per work when `translate --works` names a subset without --per-work
PILOT_PER_WORK = 10
JUDGE_MODES = (("without_commentary", False), ("with_commentary", True))


def _map(fn, xs, workers):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, xs))


def _run(model, fn, xs, workers, default=8):
    """`_map` with `model`'s concurrency, reporting the wall time a serverless endpoint may have billed."""
    start = monotonic()
    out = _map(fn, xs, workers or model.workers or default)
    if model.serverless:
        print(f"{model.name}: {len(xs)} items in {monotonic() - start:.0f}s, compare with the RunPod billing page", file=sys.stderr)
    return out


def _scored(summary):
    """How many items a summary actually scored, per compared model or judge mode."""
    modes = [mode for mode, _ in JUDGE_MODES]
    if "judge" in summary:
        return {(c, mode): v[mode]["scored"] for c, v in summary.items() if isinstance(v, dict) for mode in modes}
    if modes[0] in summary:
        return {mode: summary[mode]["n_clean"] + summary[mode]["n_planted"] for mode in modes}
    n = summary.get("n", summary.get("all", {}).get("n", 0))
    if "models" in summary:
        return {m: n - v.get("failed", 0) for m, v in summary["models"].items()}
    return {"": n - summary.get("failed", 0)}


def _failed(tallies):
    """Failed requests anywhere in a summary."""
    if not isinstance(tallies, dict):
        return 0
    return tallies.get("failed", 0) + sum(_failed(v) for v in tallies.values())


def _destination(name, summary, item_ids, full):
    """results/, unless this run is a subset, had a failed request, or would replace a summary that covers more;
    then results/partial/."""
    full = full and not _failed(summary)
    old_path = OUT / f"{name}.json"
    if full and old_path.exists():
        new, old = _scored(summary), _scored(json.loads(old_path.read_text()))
        full = all(new.get(k, -1) >= v for k, v in old.items())
        meta_path = OUT / f"{name}.meta.json"
        # judge scores are only comparable over the same items; the other evals are pinned by manifest.json
        if name.startswith("judge") and meta_path.exists():
            full = full and set(json.loads(meta_path.read_text())["item_ids"]) <= set(item_ids)
    return OUT if full else OUT / "partial"


def _save(name, summary, *, item_ids, prompt, request, full, corpus=None, rows=None, extra=None):
    """Write a summary and, next to it, what it was computed from. `rows` are per-item outputs, kept out of git."""
    out = _destination(name, summary, item_ids, full)
    meta = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "corpus_commit": manifest.commit(corpus) if corpus else None,
        "request": request,
        "prompt": prompt,
        **(extra or {}),
        "item_ids": item_ids,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(summary, indent=1))
    (out / f"{name}.meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    if rows is not None:
        (out / "raw").mkdir(exist_ok=True)
        (out / "raw" / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    if out != OUT:
        print(f"partial run: wrote {out / name}.json, left results/ as it was", file=sys.stderr)


def _judge_prompts():
    blank = {k: f"{{{k}}}" for k in ("sanskrit", "english", "gretil_bhashya_iast", "dipika_iast")}
    return {mode: judge.prompt(blank, flag) for mode, flag in JUDGE_MODES}


def _sandhi_split(data, per_tag):
    """The frozen (demos, test), or a fresh sample when `per_tag` asks for one."""
    return manifest.sandhi_items(data) if per_tag is None else sandhi.split_demos_and_test(data, per_tag)


def _sandhi_provenance(data, demos, test):
    """Ids and a blank prompt, so that no SandhiKosh text lands in a committed file."""
    ids = manifest.sandhi_ids(data)
    item_ids = [ids[id(i)] for i in test]
    return {
        "item_ids": item_ids,
        "prompt": sandhi.prompt([], "{word}"),
        "extra": {"demo_ids": [ids[id(i)] for i in demos]},
        "full": item_ids == manifest.load()["sandhi"]["ids"],
    }


def _verses(corpus, per_work=None, works=None):
    """The frozen verses, or a fresh sample when `works` or `per_work` asks for one."""
    if per_work is None and not works:
        return manifest.translate_items(corpus)
    return translate.select(corpus, works or translate.PILOT_WORKS, PILOT_PER_WORK if per_work is None else per_work)


def _is_frozen_verses(ids):
    return sorted(ids) == sorted(manifest.load()["translate"]["ids"])


def sandhi_row(item, reply):
    pred = sandhi.parse(reply.answer)
    return {"tag": item.tag, "word": item.word, "gold": list(item.parts), "pred": list(pred), "status": reply.status, **sandhi.score_one(item, pred)}


def sandhi_summary(model, per_tag, rows):
    return {"model": model, "shots": sandhi.SHOTS, "per_tag": per_tag, **tally(r["status"] for r in rows), **sandhi.aggregate(rows)}


def translate_summary(model, per_work, items, replies):
    hyps = [r.answer for r in replies]
    refs = [i["english"] for i in items]
    summary = {"model": model, "per_work": per_work, **metrics.chrf(hyps, refs), **tally(r.status for r in replies)}
    by = {}
    for w in sorted({i["work"] for i in items}):
        idx = [k for k, i in enumerate(items) if i["work"] == w]
        by[w] = metrics.chrf([hyps[k] for k in idx], [refs[k] for k in idx])["chrf++"]
    summary["by_work"] = by
    return summary


def run_sandhi(a):
    model = models.load(a.model)
    data = sandhi.load(a.data)
    demos, test = _sandhi_split(data, a.per_tag)

    def one(item):
        return sandhi_row(item, complete(model, sandhi.prompt(demos, item.word), max_tokens=SANDHI_TOKENS))

    rows = _run(model, one, test, a.workers)
    summary = sandhi_summary(a.model, manifest.PER_TAG if a.per_tag is None else a.per_tag, rows)
    _save(f"sandhi_{a.model}", summary, **_sandhi_provenance(data, demos, test), request=params(model, SANDHI_TOKENS), rows=rows)
    print(json.dumps(summary["all"]), a.model)


def run_sandhi_byt5(a):
    data = sandhi.load(a.data)
    demos, test = _sandhi_split(data, a.per_tag)
    preds = byt5.split([i.word for i in test], a.batch_size)
    rows = [sandhi_row(i, Reply(" + ".join(p), "stop")) for i, p in zip(test, preds)]
    summary = sandhi_summary(byt5.NAME, manifest.PER_TAG if a.per_tag is None else a.per_tag, rows)
    # zero-shot: the demos are only held out, so the items match the other models'
    provenance = {**_sandhi_provenance(data, demos, test), "prompt": byt5.PREFIX + "{iast_word}"}
    _save(f"sandhi_{byt5.NAME}", summary, **provenance, request={"model": byt5.MODEL, "revision": byt5.REVISION}, rows=rows)
    print(json.dumps(summary["all"]), byt5.NAME)


def run_sandhi_report(a):
    loaded = [models.load(m) for m in a.models]
    data = sandhi.load(a.data)
    demos, test = _sandhi_split(data, a.per_tag)
    replies = {m.name: [lookup(m, sandhi.prompt(demos, i.word), SANDHI_TOKENS) for i in test] for m in loaded}
    shared = [k for k in range(len(test)) if all(r[k] is not None for r in replies.values())]
    items = [test[k] for k in shared]
    out = sandhi.compare(items, {m: [sandhi.parse(r[k].answer) for k in shared] for m, r in replies.items()})
    for m, r in replies.items():
        out["models"][m] = tally(r[k].status for k in shared)
    _save("sandhi_report", out, **_sandhi_provenance(data, demos, items), request={m.name: params(m, SANDHI_TOKENS) for m in loaded})
    print(json.dumps(out, indent=1))


def _translate_items(a):
    """(items, per_work) of the chosen dataset."""
    if a.dataset == "mitrasamgraha":
        if a.works:
            raise SystemExit("--works selects corpus works, not Mitrasamgraha files")
        items = mitrasamgraha.load(mitrasamgraha.TEST)
        return (items if a.per_work is None else mitrasamgraha.sample(items, a.per_work)), a.per_work
    frozen = a.per_work is None and not a.works
    per_work = manifest.PER_WORK if frozen else PILOT_PER_WORK if a.per_work is None else a.per_work
    return _verses(a.corpus, a.per_work, a.works), per_work


def _retrieval(a, items):
    """(shots per item, provenance), from a pool screened against the frozen verses and the items being scored."""
    pairs = mitrasamgraha.load(a.pairs)
    clean = retrieval.screen(pairs, manifest.translate_items(a.corpus) + items)
    find = retrieval.retriever(clean)
    ours = a.pairs.resolve().is_relative_to(mitrasamgraha.ROOT_DIR)
    provenance = {
        "shots": a.shots,
        # no local paths in a committed file
        "pairs": str(a.pairs.resolve().relative_to(mitrasamgraha.ROOT_DIR)) if ours else a.pairs.name,
        "pairs_commit": mitrasamgraha.COMMIT if ours else None,
        "pool": len(clean),
        "screened_out": len(pairs) - len(clean),
        "overlap": retrieval.OVERLAP,
        "run": retrieval.RUN,
    }
    return [find(i["sanskrit"], a.shots) for i in items], provenance


def run_translate(a):
    model = models.load(a.model)
    items, per_work = _translate_items(a)
    name, extra = f"translate_{a.model}", {}
    if a.dataset == "mitrasamgraha":
        name, extra = f"{name}_mitrasamgraha", {"dataset_commit": mitrasamgraha.COMMIT}
    shots = [()] * len(items)
    if a.shots:
        shots, extra["retrieval"] = _retrieval(a, items)
        name = f"{name}_rag{a.shots}"

    def one(job):
        item, examples = job
        return complete(model, translate.prompt(item["sanskrit"], examples), max_tokens=TRANSLATE_TOKENS)

    replies = _run(model, one, list(zip(items, shots)), a.workers)
    summary = translate_summary(a.model, per_work, items, replies)
    if a.bleurt:
        summary |= metrics.bleurt([r.answer for r in replies], [i["english"] for i in items], a.bleurt)
    ids = [i["id"] for i in items]
    whole = a.per_work is None if a.dataset == "mitrasamgraha" else _is_frozen_verses(ids)
    example = [{"sanskrit": "{shot_sanskrit}", "english": "{shot_english}"}] if a.shots else []
    _save(
        name,
        summary,
        item_ids=ids,
        prompt=translate.prompt("{sanskrit}", example),
        request=params(model, TRANSLATE_TOKENS),
        # another pair set is another experiment under the same name
        full=whole and (not a.shots or a.pairs == mitrasamgraha.PAIRS),
        corpus=a.corpus if a.dataset == "corpus" else None,
        extra=extra,
        rows=[{"id": i["id"], "work": i["work"], "hyp": r.answer, "status": r.status} for i, r in zip(items, replies)],
    )
    print(json.dumps({k: summary[k] for k in ("chrf++", "chrf", "bleurt", "n") if k in summary}), a.model)


def _save_comparison(name, a, out, ids):
    _save(
        name,
        out,
        item_ids=ids,
        prompt=translate.prompt("{sanskrit}"),
        request={m: params(models.load(m), TRANSLATE_TOKENS) for m in a.models},
        full=_is_frozen_verses(ids),
        corpus=a.corpus,
    )
    print(json.dumps(out, indent=1))


def run_report(a):
    _save_comparison("translate_report", a, *report.report(a.models, _verses(a.corpus, a.per_work)))


def run_progress(a):
    items = _verses(a.corpus, a.per_work)
    for name in a.models:
        m = models.load(name)
        replies = [lookup(m, translate.prompt(i["sanskrit"]), TRANSLATE_TOKENS) for i in items]
        done = sum(r is not None and r.status == "ok" for r in replies)
        print(f"{name}: {done}/{len(items)} ({100 * done // len(items)}%)")


def run_similarity(a):
    _save_comparison("similarity_report", a, *similarity.report(a.models, _verses(a.corpus, a.per_work)))


def run_judge(a):
    model = models.load(a.model)
    items = json.loads((a.items / "test_items.json").read_text())
    key = json.loads((a.items / "test_key.json").read_text())
    out = {"model": a.model}
    for mode, flag in JUDGE_MODES:
        rows = _run(model, lambda it: judge.run(model, it, flag), items, a.workers, default=2)
        out[mode] = {**judge.planted_check(rows, key), **tally(r["status"] for r in rows)}
        (OUT / "raw").mkdir(parents=True, exist_ok=True)
        (OUT / "raw" / f"judge_{a.model}_{mode}.json").write_text(json.dumps(rows, ensure_ascii=False))
    _save(f"judge_{a.model}", out, item_ids=[i["id"] for i in items], prompt=_judge_prompts(), request=params(model, judge.MAX_TOKENS), full=True)
    print(json.dumps(out, indent=1))


def run_judge_candidates(a):
    judge_model = models.load(a.judge)
    pilot = json.loads((a.items / "pilot_bsb_madhva.json").read_text())
    items = judge.candidate_items(pilot, a.n)
    candidates = [models.load(c) for c in a.candidates]
    judge.require_independent(judge_model, candidates)
    translations, judged, again = {}, {}, {}
    for cm in candidates:
        cand = cm.name
        # the second run translates and judges everything afresh, to measure the noise floor
        for repeat, scores in enumerate((judged, again)):
            replies = _run(cm, lambda it: complete(cm, translate.prompt(it["sanskrit"]), max_tokens=CANDIDATE_TOKENS, repeat=repeat), items, a.workers, default=2)
            if not repeat:
                translations[cand] = tally(r.status for r in replies)
            for mode, flag in JUDGE_MODES:
                scores[cand, mode] = _run(judge_model, lambda p: judge.run(judge_model, {**p[0], "english": p[1].answer, "translation_status": p[1].status}, flag, repeat), list(zip(items, replies)), a.workers, default=2)
    out = {"judge": a.judge, "n": len(items)}
    for cand in a.candidates:
        out[cand] = {"translations": translations[cand]}
    for mode, _ in JUDGE_MODES:
        scored = judge.compare({c: judged[c, mode] for c in a.candidates})
        floor = judge.noise_floor({c: judged[c, mode] for c in a.candidates}, {c: again[c, mode] for c in a.candidates})
        for cand in a.candidates:
            # failures of either run count, so that an unmeasured floor keeps the summary partial
            statuses = [r["status"] for r in judged[cand, mode] + again[cand, mode]]
            out[cand][mode] = {**scored[cand], "noise_floor": floor[cand], **tally(statuses)}
            print(cand, mode, scored[cand]["mean_mqm"], "noise", floor[cand]["diff_of_means"], flush=True)
    _save(
        f"judge_candidates_{a.judge}",
        out,
        item_ids=[i["id"] for i in items],
        prompt={"translate": translate.prompt("{sanskrit}"), **_judge_prompts()},
        request={"judge": params(judge_model, judge.MAX_TOKENS), **{c: params(models.load(c), CANDIDATE_TOKENS) for c in a.candidates}},
        full=a.n == CANDIDATE_ITEMS,
    )


def _workload(a):
    """(prompt characters, output tokens) per request of one full run."""
    if a.eval == "sandhi":
        demos, test = manifest.sandhi_items(sandhi.load(a.data))
        return [(len(sandhi.prompt(demos, i.word)[0]["content"]), SANDHI_TOKENS / 2) for i in test]
    items = mitrasamgraha.load(mitrasamgraha.TEST) if a.eval == "mitrasamgraha" else manifest.translate_items(a.corpus)
    # the reply is taken to be about as long as the reference
    return [(len(translate.prompt(i["sanskrit"])[0]["content"]), len(i["english"]) / estimate.CHARS_PER_TOKEN) for i in items]


def run_estimate(a):
    requests = _workload(a)
    chars = sum(c for c, _ in requests)
    for name in a.models:
        m = models.entry(name)
        if "usd_per_hour" not in m:
            print(f"{name}: not a rented GPU, no estimate")
            continue
        out = sum(t + m.get("reasoning_tokens", 0) for _, t in requests)
        speed = a.tps or m["tokens_per_second"]
        low, high = (estimate.seconds(chars, out, s, m["load_seconds"], m["idle_seconds"]) for s in (speed, speed / 3))
        print(
            f"{name}: {len(requests)} requests on {m['gpu']} at ${m['usd_per_hour']}/h: "
            f"{low / 60:.0f} min ${estimate.usd(low, m['usd_per_hour']):.2f} at {speed:.0f} tok/s, "
            f"{high / 60:.0f} min ${estimate.usd(high, m['usd_per_hour']):.2f} at a third of that"
        )


def main():
    ap = argparse.ArgumentParser(prog="grantha-evals")
    sub = ap.add_subparsers(required=True)
    s = sub.add_parser("sandhi")
    s.add_argument("model", choices=models.names())
    s.add_argument("--data", type=Path, default=DEFAULT_SANDHIKOSH)
    s.add_argument("--per-tag", type=int, help="score a fresh sample instead of manifest.json")
    s.add_argument("--workers", type=int, help="requests in flight; default from models.toml, else 8")
    s.set_defaults(fn=run_sandhi)
    sr = sub.add_parser("sandhi-report")
    sr.add_argument("models", nargs="+", choices=models.names())
    sr.add_argument("--data", type=Path, default=DEFAULT_SANDHIKOSH)
    sr.add_argument("--per-tag", type=int)
    sr.set_defaults(fn=run_sandhi_report)
    t = sub.add_parser("translate")
    t.add_argument("model", choices=models.names())
    t.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    t.add_argument("--works", nargs="*")
    t.add_argument("--per-work", type=int, help="score a fresh sample instead of manifest.json")
    t.add_argument("--workers", type=int, help="requests in flight; default from models.toml, else 8")
    t.add_argument("--dataset", choices=["corpus", "mitrasamgraha"], default="corpus", help="mitrasamgraha is its test split")
    t.add_argument("--shots", type=int, default=0, help=f"retrieved examples per verse, e.g. {retrieval.SHOTS}")
    t.add_argument("--pairs", type=Path, default=mitrasamgraha.PAIRS, help="directory of Sanskrit<TAB>English .tsv files")
    t.add_argument("--bleurt", type=Path, help="BLEURT checkpoint directory; adds its mean score")
    t.set_defaults(fn=run_translate)
    b = sub.add_parser("sandhi-byt5")
    b.add_argument("--data", type=Path, default=DEFAULT_SANDHIKOSH)
    b.add_argument("--per-tag", type=int, help="score a fresh sample instead of manifest.json")
    b.add_argument("--batch-size", type=int, default=16)
    b.set_defaults(fn=run_sandhi_byt5)
    r = sub.add_parser("report")
    r.add_argument("models", nargs="+", choices=models.names())
    r.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    r.add_argument("--per-work", type=int)
    r.set_defaults(fn=run_report)
    q = sub.add_parser("similarity")
    q.add_argument("models", nargs="+", choices=models.names())
    q.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    q.add_argument("--per-work", type=int)
    q.set_defaults(fn=run_similarity)
    j = sub.add_parser("judge")
    j.add_argument("model", choices=models.names())
    j.add_argument("--items", type=Path, default=ROOT.parent / "judge")
    j.add_argument("--workers", type=int, help="requests in flight; default from models.toml, else 2")
    j.set_defaults(fn=run_judge)
    c = sub.add_parser("judge-candidates")
    c.add_argument("judge", choices=models.names())
    c.add_argument("candidates", nargs="+", choices=models.names())
    c.add_argument("--n", type=int, default=CANDIDATE_ITEMS)
    c.add_argument("--items", type=Path, default=ROOT.parent / "judge")
    c.add_argument("--workers", type=int, help="requests in flight; default from models.toml, else 2")
    c.set_defaults(fn=run_judge_candidates)
    g = sub.add_parser("progress")
    g.add_argument("models", nargs="+", choices=models.names())
    g.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    g.add_argument("--per-work", type=int)
    g.set_defaults(fn=run_progress)
    e = sub.add_parser("estimate", help="GPU cost of a full run on a rented endpoint; sends nothing")
    e.add_argument("models", nargs="+", choices=models.names())
    e.add_argument("--eval", choices=["translate", "sandhi", "mitrasamgraha"], default="translate")
    e.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    e.add_argument("--data", type=Path, default=DEFAULT_SANDHIKOSH)
    e.add_argument("--tps", type=float, help="measured output tokens per second, instead of the guess in models.toml")
    e.set_defaults(fn=run_estimate)
    a = ap.parse_args()
    a.fn(a)
