# RunPod serverless

One vLLM endpoint per model, because an endpoint caches one model. Nothing here has run against a live endpoint yet: start with the smoke run.

## Once

1. Add credits, then create an API key in the console.
2. Save it, without it landing in shell history:

       (umask 077; printf 'RunPod API key: '; read -rs k; printf '%s' "$k" > ~/.runpod_key)

   `RUNPOD_API_KEY` in the environment works too.

## Create an endpoint

Console: Serverless, New endpoint, the **vLLM** worker from the Hub, latest version. **This starts billing as soon as a worker runs.**

| Setting | Value | Why |
| --- | --- | --- |
| Model | the `id` from `models.toml` | cached model: download time is not billed |
| GPU | the one in the table below, and no other tier | the estimate assumes its rate |
| Active workers | 0 | scale to zero |
| Max workers | 1 | one warm worker takes the whole batch; also caps spend |
| GPUs per worker | 1 | |
| Idle timeout | 60 s | billed; long enough to bridge two commands |
| Execution timeout | 600 s (default) | |
| FlashBoot | on | |

Environment variables, on every endpoint:

    MODEL_REVISION=<revision from models.toml>
    MAX_MODEL_LEN=16384
    MAX_CONCURRENCY=64
    DTYPE=bfloat16

`workers` in `models.toml` (64) is the client's concurrency; keep `MAX_CONCURRENCY` at least as high.

| Entry | Weights | GPU | Extra settings |
| --- | --- | --- | --- |
| `mitra-qwen-9b-runpod` | 18 GB | 48 GB (A40 / A6000, $1.22/h) | |
| `qwen3.5-9b-runpod` | 19 GB | 48 GB | |
| `qwen3.8-27b-runpod` | 56 GB | 80 GB (A100, $2.99/h) | |
| `gemma-4-31b-runpod` | 63 GB | 80 GB | |
| `gemma-4-26b-runpod` | 52 GB | 80 GB | |
| `gemma-3-27b-runpod` | 55 GB | 80 GB | gated: accept the licence on Hugging Face, add `HF_TOKEN` as a RunPod secret |
| `mistral-small-3.2-runpod` | 48 GB | 80 GB | `VLLM_EXTRA_ARGS=--tokenizer-mode mistral --config-format mistral --load-format mistral` |
| `sarvam-m-runpod` | 47 GB | 80 GB | |
| `gpt-oss-120b-runpod` | 65 GB | 80 GB | `REASONING_PARSER=openai_gptoss` |

Then point the entry at the endpoint. The variable and file are its `endpoint_env` and `endpoint_file`; the value is the endpoint id or a full base URL.

    echo <endpoint id> > ~/.runpod_endpoint_mitra

## Run

    grantha-evals estimate mitra-qwen-9b-runpod                  # sends nothing
    grantha-evals translate mitra-qwen-9b-runpod --per-work 1    # smoke run, writes to results/partial/
    grantha-evals translate mitra-qwen-9b-runpod
    grantha-evals sandhi mitra-qwen-9b-runpod
    grantha-evals translate mitra-qwen-9b-runpod --dataset mitrasamgraha
    grantha-evals report mitra-qwen-9b-runpod gemma-4-31b-runpod

The first uncached request waits for a worker (up to 30 minutes of retries) before the rest are sent. A fully cached run sends nothing.

After the smoke run, check the endpoint's logs for errors and `results/raw/` for stray reasoning text or cut-off replies.

## Cost

Full runs, from `grantha-evals estimate` on 2026-12-23. **The throughput is a guess**; the higher figure assumes a third of it. Rates are the listed serverless rates. Each includes 5 minutes of model load and 60 s of idle timeout.

| Entry | translate (1221) | sandhi (600) | mitrasamgraha (5552) |
| --- | --- | --- | --- |
| `mitra-qwen-9b-runpod`, `qwen3.5-9b-runpod` | $0.18 to 0.31 | $0.13 to 0.16 | $0.40 to 0.96 |
| the other 80 GB entries | $0.45 to 0.97 | $0.33 to 0.44 | $0.98 to 3.38 |
| `gpt-oss-120b-runpod` | $1.09 to 2.66 | $0.63 to 1.31 | $3.89 to 11.06 |

$10 of credit covers translate and sandhi for MITRA and two 27-31B models with room for retries. Once a run has finished, take the real tokens per second from the endpoint's metrics and pass it as `--tps`.

## Keep the bill down

- A worker bills while loading, generating and idling. Cached-model download is not billed.
- Ctrl-C stops the client, not the jobs already queued. Purge the queue from the endpoint page.
- A request that times out on the client (900 s) is sent again while the first job may still run.
- After a session, set max workers to 0 or delete the endpoint.

## Cache and results

- Replies are cached by base URL, request and `revision`. A new endpoint has a new URL, so its replies are asked afresh.
- Same endpoint, new weights: change `revision` in `models.toml` and `MODEL_REVISION` on the endpoint together. RunPod's model cache pins the revision current when the Model field was set, so re-save that field too.
- Run `report` before deleting an endpoint, or keep its id: without it the cached replies are not found.
- `-runpod` entries have their own result files. Their serving (bf16, thinking off) differs from the OpenRouter entries, so do not mix the two in one claim.
- Run metadata records `runpod-serverless` instead of the endpoint URL.

## Sources

Read on 2026-12-23: [pricing](https://www.runpod.io/pricing), [serverless billing](https://docs.runpod.io/serverless/pricing), [vLLM worker variables](https://docs.runpod.io/serverless/vllm/environment-variables), [OpenAI compatibility](https://docs.runpod.io/serverless/vllm/openai-compatibility), [endpoint settings](https://docs.runpod.io/serverless/endpoints/endpoint-configurations), [model caching](https://docs.runpod.io/serverless/endpoints/model-caching), [worker-vllm](https://github.com/runpod-workers/worker-vllm), [MITRA model card](https://huggingface.co/buddhist-nlp/mitra-qwen35-translate).
