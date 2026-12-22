# evals

Open-model evals on the Grantha Sanskrit corpus. Every model is reached through an OpenAI-compatible API, so nothing here needs a GPU.

Order of work: sandhi splitting (SandhiKosh), chrF++ translation score, semantic similarity against the English reference, then a GEMBA-MQM style judge that also reads the commentary, checked against a human-labelled set.

## Setup

    uv venv && uv pip install -e ".[dev]"
    pytest

Models live in `models.toml`. Keys come from the env var named there, then the key file. Responses are cached on disk under `cache/`, so reruns are free.

## Run

    grantha-evals sandhi <model> [--per-tag N]
    grantha-evals translate <model> [--per-work N] [--works philosophical/samkhyakarika ...]
    grantha-evals sandhi-report <model> <model> ...
    grantha-evals report <model> <model> ...

By default these score the items frozen in `manifest.json` (1221 verses and 600 sandhi words, ids and digests only), so all models see the same set. A run over any other set, or one that would cover less than the stored summary, writes to `results/partial/` (ignored) and leaves `results/` alone.

Reports give paired 95% bootstrap intervals both by item and by cluster (the work for translation, the SandhiKosh sheet for sandhi), next to a baseline that copies the Sanskrit or never splits.

`python tools/rescore_cache.py <rev>` re-scores replies cached on another revision, offline.

Sandhi needs SandhiKosh (research use only, not redistributed here): `--data` defaults to `../tokenizer/data/SandhiKosh`. Translation reads `../corpus` by default. Summaries land in `results/` with a `.meta.json` next to each, per-item outputs in `results/raw/` (ignored).

## Scoring notes

- chrF++ is sacreBLEU `word_order=2`; the signature is written next to every score.
- Sandhi reports exact component match and boundary F1 (a boundary counts within one letter, as in the tokenizer eval). Five fixed few-shot demos come from the UoH sheet and are excluded from scoring.
- The English reference is one translator's rendering, not gold. Read scores against the human-human ceiling, not against 100.

## Results

![Model comparison](results/model_comparison.svg)

Sanskrit to English, scored against the reference translation.

| Model | chrF++ | BGE similarity |
| --- | --- | --- |
| Gemma-4-31B | 30.21 | 0.745 |
| Qwen3.8-27B | 29.12 | 0.734 |
| MITRA-Qwen 9B | 27.49 | 0.717 |

Gemma-4-31B leads on both scores, and every paired difference is statistically significant (95% bootstrap interval excludes zero). Dharmamitra's independent arena also favors Gemma at the ~30B dense size.

The table comes from the older Google and Groq serving, on the 1112 verses every model had a reply for, so it is not like-for-like with runs through OpenRouter. The stored Qwen translate summary (`results/translate_qwen3.8-27b.json`) covers 1118 of the 1221 frozen verses.

Sandhi and judge summaries are in `results/`. The figure is built by `tools/plot_compare.py`.
