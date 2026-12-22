import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# third-party data and checkpoints, never committed
DOWNLOADS = ROOT / "downloads"


@dataclass(frozen=True)
class Model:
    name: str
    id: str
    base_url: str
    key: str
    extra: dict = field(default_factory=dict)
    pinned: bool = False
    min_tokens: int = 0
    revision: str | None = None
    # weight lineage: a judge is refused for candidates of its own family
    family: str = ""
    # default number of requests in flight; None leaves it to the command
    workers: int | None = None
    # seconds for one attempt, and for one request across retries
    timeout: float = 300
    max_wait: float = 900
    # scales to zero, so the first request waits for a worker to load the weights
    serverless: bool = False


def _secret(what, env, file):
    if os.environ.get(env):
        return os.environ[env].strip()
    path = Path(file).expanduser()
    if path.exists():
        return path.read_text().strip()
    raise SystemExit(f"no {what}: set {env} or write {path}")


def entry(name, config=ROOT / "models.toml"):
    """A model's settings, over its profile's, over the defaults. Reads no key or endpoint."""
    cfg = tomllib.loads(config.read_text())
    for m in cfg["model"]:
        if m["name"] == name:
            profile = cfg["profile"][m["profile"]] if "profile" in m else {}
            merged = {**cfg["defaults"], **profile, **m}
            if "gpu" in merged:
                merged["usd_per_hour"] = cfg["gpu"][merged["gpu"]]["usd_per_hour"]
            return merged
    raise SystemExit(f"unknown model {name!r}, known: {[m['name'] for m in cfg['model']]}")


def load(name, config=ROOT / "models.toml"):
    m = entry(name, config)
    base_url = m["base_url"]
    if "endpoint_env" in m:
        endpoint = _secret("endpoint", m["endpoint_env"], m["endpoint_file"])
        base_url = endpoint.rstrip("/") if endpoint.startswith("http") else base_url.format(endpoint=endpoint)
    return Model(
        name=name,
        id=m["id"],
        base_url=base_url,
        key=_secret("API key", m["key_env"], m["key_file"]),
        extra=m.get("extra", {}),
        pinned=m.get("pinned", False),
        min_tokens=m.get("min_tokens", 0),
        revision=m.get("revision"),
        family=m["family"],
        workers=m.get("workers"),
        timeout=m.get("timeout", Model.timeout),
        max_wait=m.get("max_wait", Model.max_wait),
        serverless=m.get("serverless", False),
    )


def names(config=ROOT / "models.toml"):
    return [m["name"] for m in tomllib.loads(config.read_text())["model"]]
