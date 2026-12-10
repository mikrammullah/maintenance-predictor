"""Site settings (set once by an admin) and API-key storage.

- Non-secret settings live in config/site.yaml (git-ignored: it describes one site).
- API keys live in .secrets.env (git-ignored, file mode 600) or in real environment
  variables. Nothing in this module ever returns a key's value to the UI.
"""
from __future__ import annotations

import os
import stat
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml
from dotenv import dotenv_values, load_dotenv

ROOT = Path(__file__).resolve().parent.parent


def site_dir() -> Path:
    """Folder for one site's data (settings file is separate). Override with MP_SITE_DIR."""
    return Path(os.getenv("MP_SITE_DIR", ROOT / "data" / "site"))


def settings_path() -> Path:
    return Path(os.getenv("MP_SETTINGS_FILE", ROOT / "config" / "site.yaml"))


def secrets_path() -> Path:
    return Path(os.getenv("MP_SECRETS_FILE", ROOT / ".secrets.env"))


# Which environment variable holds the key for each provider.
KEY_VARS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openai_compatible": "LLM_API_KEY",
}
SECRET_NAMES = set(KEY_VARS.values()) | {"ADMIN_PASSWORD"}

MIN_FAILURES_DEFAULT = 10


@dataclass
class SiteSettings:
    equipment_type: str = ""
    sample_interval: float = 1.0
    sample_unit: str = "cycles"  # what one step (row) means: cycles, minutes, hours...
    horizon_steps: int = 30  # warn this many steps before failure; changing it needs a retrain
    min_failures: int = MIN_FAILURES_DEFAULT  # go/no-go gate for failure prediction
    sensor_descriptions: dict = field(default_factory=dict)  # sensor -> "bearing temperature, deg C"
    data_spec: dict | None = None  # DataSpec fields for the site's CSV
    llm_provider: str = "anthropic"  # anthropic | openai | gemini | openai_compatible | none
    llm_model: str = ""
    llm_base_url: str = ""  # for openai_compatible: Ollama, vLLM, LM Studio, OpenRouter, Groq...
    site_name: str = ""
    equipment: list = field(default_factory=list)  # [{type, sensors: [{key, label, unit, limit_high, limit_low}]}]
    prompt_version: str = "v1"  # prompts/<version>.txt; switch only after prompt_eval passes

    @classmethod
    def load(cls) -> "SiteSettings | None":
        p = settings_path()
        if not p.exists():
            return None
        raw = yaml.safe_load(p.read_text()) or {}
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def save(self) -> None:
        p = settings_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        for k, v in data.items():  # belt and braces: no secret ever lands in the YAML
            if isinstance(v, str) and k in {"llm_model", "llm_base_url"} and "key=" in v.lower():
                raise ValueError(f"{k} looks like it contains a key; put keys in the key field instead.")
        p.write_text(yaml.safe_dump(data, sort_keys=False))


# ---------------- secrets ----------------
def load_secrets() -> None:
    """Load .env then .secrets.env into the environment. Real env vars always win."""
    load_dotenv(ROOT / ".env", override=False)
    if secrets_path().exists():
        load_dotenv(secrets_path(), override=False)


def secret_is_set(name: str) -> bool:
    return bool(os.getenv(name, "").strip())


def secret_source(name: str) -> str:
    """'secrets file', 'environment' or 'not set'. Never the value."""
    if secrets_path().exists() and dotenv_values(secrets_path()).get(name):
        return "secrets file"
    return "environment" if secret_is_set(name) else "not set"


def set_secret(name: str, value: str | None) -> None:
    """Write (or with value None/"" remove) one secret in .secrets.env, mode 600."""
    if name not in SECRET_NAMES:
        raise ValueError(f"Unknown secret {name}")
    if value is not None and any(c in value for c in "\n\r'"):
        raise ValueError("A key cannot contain line breaks or single quotes.")
    p = secrets_path()
    current = {k: v for k, v in dotenv_values(p).items() if v} if p.exists() else {}
    if value:
        current[name] = value.strip()
    else:
        current.pop(name, None)
    p.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(f"{k}='{v}'\n" for k, v in sorted(current.items()))
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, stat.S_IRUSR | stat.S_IWUSR)
    with os.fdopen(fd, "w") as f:
        f.write(body)
    os.chmod(p, stat.S_IRUSR | stat.S_IWUSR)
    if value:
        os.environ[name] = value.strip()
    else:
        os.environ.pop(name, None)
