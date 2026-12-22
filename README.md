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

## Rented GPUs

The `-runpod` entries in `models.toml` run open models on RunPod serverless vLLM: setup, commands and cost in [docs/runpod.md](docs/runpod.md).

## Optional arms

Third-party data and checkpoints go to `downloads/` (ignored). Nothing from it belongs in a commit.

**Retrieval few-shot** (the RAG arm of [arXiv 2601.07314](https://arxiv.org/abs/2601.07314), with BM25 over character 4-grams instead of LaBSE):

    python tools/fetch_mitrasamgraha.py
    grantha-evals translate <model> --shots 5 [--pairs <dir of tsv>]

Before indexing, every pair that overlaps a frozen or scored verse is dropped: 30% of the shorter side's character 8-grams on the romanised Sanskrit, or of its 25-grams on the English. A pair is also dropped when it shares a half verse (a part between dandas, 20 letters or more) or a run of 24 Sanskrit letters with a verse, ignoring closing colophons and opening "X uvāca" tags. Spellings of anusvara and class nasals are unified first. This does not catch paraphrase, shorter quotations, or quotations with variant readings. The result is `results/translate_<model>_rag5.json`.

**Mitrasamgraha test split** (5552 pairs):

    python tools/fetch_mitrasamgraha.py
    grantha-evals translate <model> --dataset mitrasamgraha [--per-work N] [--shots 5]

Licence: the [dataset repository](https://github.com/dharmamitra/mitrasamgraha-dataset) has no LICENSE file or README. The paper describes a CC BY-SA 4.0 subset and pairs under BY-NC-ND, and does not settle the status of each test file. Retrieval reads only the `cc-by-sa` train folder by default. Do not redistribute the text.

**BLEURT** next to chrF++ (needs TensorFlow and a 2 GB checkpoint):

    uv pip install "git+https://github.com/google-research/bleurt.git@cebe7e6f996b40910cfaa520a63db47807e3bf5c"
    mkdir -p downloads/bleurt && curl -L -o downloads/bleurt/BLEURT-20.zip https://storage.googleapis.com/bleurt-oss-21/BLEURT-20.zip
    unzip downloads/bleurt/BLEURT-20.zip -d downloads/bleurt
    grantha-evals translate <model> --bleurt downloads/bleurt/BLEURT-20

**ByT5-Sanskrit sandhi baseline** ([model](https://huggingface.co/chronbmm/sanskrit5-multitask), no licence stated), run on this machine:

    uv pip install -e ".[local]"
    grantha-evals sandhi-byt5

## Scoring notes

- `judge-candidates` refuses a judge of the same `family` (`models.toml`) as any candidate. It reports MQM (100 minus 25, 5 or 1 per critical, major or minor span, floored at 0) and translates and judges everything twice: a gap between candidates no larger than `noise_floor.diff_of_means` is noise. This follows the evaluation in [arXiv 2611.14675](https://arxiv.org/abs/2611.14675).
- ByT5-Sanskrit splits compounds into all their members, which SandhiKosh often leaves joined, so its exact match understates it.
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
