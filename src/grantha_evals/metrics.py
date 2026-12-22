from pathlib import Path

from sacrebleu.metrics import CHRF


def chrf(hyps, refs):
    """Corpus chrF++ (word_order=2) and chrF, with sacreBLEU signatures so the variant is verifiable."""
    plus, plain = CHRF(word_order=2), CHRF(word_order=0)
    return {
        "chrf++": round(plus.corpus_score(hyps, [refs]).score, 2),
        "chrf": round(plain.corpus_score(hyps, [refs]).score, 2),
        "signature": str(plus.get_signature()),
        "n": len(hyps),
    }


def bleurt(hyps, refs, checkpoint):
    """Mean BLEURT, which the Mitrasamgraha paper reports with the BLEURT-20 checkpoint."""
    try:
        from bleurt import score
    except ImportError:
        raise SystemExit("BLEURT is not installed: see the README") from None
    scores = score.BleurtScorer(str(checkpoint)).score(references=refs, candidates=hyps)
    return {"bleurt": round(sum(scores) / len(scores), 4), "bleurt_checkpoint": Path(checkpoint).name}
