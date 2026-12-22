"""The optional Mitrasamgraha data: headerless two-column TSV of IAST Sanskrit and English, one file per work."""
from .models import DOWNLOADS

URL = "https://github.com/dharmamitra/mitrasamgraha-dataset"
COMMIT = "a792673ced11e4cf73a6cccfdedae6b09c3f4e09"
ROOT_DIR = DOWNLOADS / "mitrasamgraha"
TEST = ROOT_DIR / "data" / "test"
# the BY-NC-ND half of the train split is left out unless asked for by path
PAIRS = ROOT_DIR / "data" / "train" / "cc-by-sa"


def load(directory):
    """Every pair under `directory`, as translation items. Ids are file and line, so they carry no dataset text."""
    items = []
    for path in sorted(directory.glob("*.tsv")):
        for n, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
            cols = [c.strip() for c in line.split("\t")]
            if len(cols) == 2 and all(cols):
                items.append({"id": f"{path.stem}:{n}", "work": path.stem, "sanskrit": cols[0], "english": cols[1]})
    if not items:
        raise SystemExit(f"no pairs in {directory}: run python tools/fetch_mitrasamgraha.py")
    return items


def sample(items, per_work):
    """The first `per_work` items of each work."""
    seen, out = {}, []
    for i in items:
        seen[i["work"]] = seen.get(i["work"], 0) + 1
        if seen[i["work"]] <= per_work:
            out.append(i)
    return out
