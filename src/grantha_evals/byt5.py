"""Local sandhi baseline: the ByT5-Sanskrit multitask model (Nehrdich et al., EMNLP 2024, arXiv 2409.13920).

The input format follows the authors' inference code (github.com/sebastian-nehrdich/byt5-sanskrit-analyzers): IAST
text behind the segmentation prefix "S ". The model card states no licence."""
from indic_transliteration import sanscript

from .models import DOWNLOADS

NAME = "byt5-sanskrit"
MODEL = "chronbmm/sanskrit5-multitask"
REVISION = "c0d2ada54f3d19903149425aa888a203601423f8"
PREFIX = "S "
MAX_LENGTH = 512


def encode(word):
    return PREFIX + sanscript.transliterate(word, sanscript.DEVANAGARI, sanscript.IAST)


def decode(output):
    """Devanagari parts of a segmentation, which separates words with spaces or underscores."""
    return tuple(sanscript.transliterate(p, sanscript.IAST, sanscript.DEVANAGARI) for p in output.replace("_", " ").replace("-", " ").split())


def split(words, batch_size=16):
    try:
        import torch
        from transformers import AutoTokenizer
        from transformers import T5ForConditionalGeneration
    except ImportError:
        raise SystemExit('ByT5 needs the local extra: uv pip install -e ".[local]"') from None
    where = {"revision": REVISION, "cache_dir": DOWNLOADS / "huggingface"}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **where)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = T5ForConditionalGeneration.from_pretrained(MODEL, **where).to(device).eval()
    out = []
    for k in range(0, len(words), batch_size):
        inputs = tokenizer([encode(w) for w in words[k : k + batch_size]], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_length=MAX_LENGTH)
        out += [decode(t) for t in tokenizer.batch_decode(generated, skip_special_tokens=True)]
    return out
