"""Write manifest.json from the current corpus and SandhiKosh. Changing it breaks comparability with earlier runs."""
import json

from grantha_evals import manifest, sandhi
from grantha_evals.cli import DEFAULT_CORPUS, DEFAULT_SANDHIKOSH

frozen = manifest.build(DEFAULT_CORPUS, sandhi.load(DEFAULT_SANDHIKOSH))
manifest.PATH.write_text(json.dumps(frozen, indent=1) + "\n")
print(f"{len(frozen['translate']['ids'])} verses, {len(frozen['sandhi']['ids'])} sandhi items, corpus {frozen['corpus_commit']}")
