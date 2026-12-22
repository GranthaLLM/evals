import pytest

from grantha_evals import models

RUNPOD = [n for n in models.names() if n.endswith("-runpod")]


@pytest.mark.parametrize("name", RUNPOD)
def test_runpod_entries_read_endpoint_and_key_from_env(monkeypatch, name):
    entry = models.entry(name)
    monkeypatch.setenv("RUNPOD_API_KEY", "k")
    monkeypatch.setenv(entry["endpoint_env"], "abc123")
    model = models.load(name)
    assert model.base_url == "https://api.runpod.ai/v2/abc123/openai/v1"
    assert model.serverless and model.revision and model.workers and entry["usd_per_hour"]
    monkeypatch.setenv(entry["endpoint_env"], "http://localhost:8000/v1/")
    assert models.load(name).base_url == "http://localhost:8000/v1"
