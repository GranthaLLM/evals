"""What a full run on a serverless endpoint would cost, from the run's own prompts and the guesses in models.toml."""

# rough, for Devanagari or IAST Sanskrit mixed with English
CHARS_PER_TOKEN = 2.5
# reading a prompt is this much faster than writing a reply
PREFILL_SPEEDUP = 10


def seconds(prompt_chars, output_tokens, tokens_per_second, load_seconds, idle_seconds):
    """Billed time of one warm worker: load, the batched work, then the idle timeout."""
    prompt_tokens = prompt_chars / CHARS_PER_TOKEN
    return load_seconds + (prompt_tokens / PREFILL_SPEEDUP + output_tokens) / tokens_per_second + idle_seconds


def usd(secs, usd_per_hour):
    return secs * usd_per_hour / 3600
