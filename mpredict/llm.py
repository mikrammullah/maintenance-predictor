"""LLM explanation layer. Swappable provider via LLM_PROVIDER env var.

The LLM never decides whether an alert exists. It receives facts computed by the
ML model and turns them into a plain-language explanation and suggested checks.
Every number in its reply is checked against the input facts.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .settings import KEY_VARS, SiteSettings, load_secrets

load_secrets()

DEFAULT_MODELS = {
    "anthropic": "claude-opus-5-5",
    "gemini": "gemini-flash-latest",  # Google's auto-updating alias
    "openai": None,  # model names change often: set LLM_MODEL explicitly
    "openai_compatible": None,  # whatever model the server hosts, e.g. llama3.1:8b on Ollama
}

# Base URLs for common servers that speak the OpenAI chat-completions protocol.
# The admin can pick one or type any other URL.
OPENAI_COMPATIBLE_PRESETS = {
    "Ollama (local)": "http://localhost:11434/v1",
    "LM Studio (local)": "http://localhost:1234/v1",
    "vLLM (self-hosted)": "http://localhost:8000/v1",
    "OpenRouter": "https://openrouter.ai/api/v1",
    "Groq": "https://api.groq.com/openai/v1",
    "Together AI": "https://api.together.xyz/v1",
}
PROVIDER_LABELS = {
    "anthropic": "Claude (Anthropic)",
    "openai": "OpenAI",
    "gemini": "Gemini (Google)",
    "openai_compatible": "Open-source / other (OpenAI-compatible server)",
    "none": "Off (no AI explanations)",
}

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
DEFAULT_PROMPT_VERSION = "v1"


def prompt_versions() -> list[str]:
    return sorted(p.stem for p in PROMPTS_DIR.glob("v*.txt"))


def load_prompt(version: str | None = None) -> str:
    """System prompt by version (prompts/<version>.txt). Prompts are versioned like models:
    a new one is compared with the current one on the same facts before it is switched on."""
    v = version or DEFAULT_PROMPT_VERSION
    if not re.fullmatch(r"v\d+", v):
        raise ValueError(f"Bad prompt version {v!r}")
    return (PROMPTS_DIR / f"{v}.txt").read_text().strip()


SYSTEM_PROMPT = load_prompt(DEFAULT_PROMPT_VERSION)


class LLMUnavailable(RuntimeError):
    pass


def current_config() -> dict:
    """Provider settings: the admin's site settings if saved, else environment variables."""
    site = SiteSettings.load()
    if site is not None:
        return {"provider": (site.llm_provider or "none").lower(), "model": site.llm_model.strip(),
                "base_url": site.llm_base_url.strip(), "prompt_version": site.prompt_version}
    return {"provider": os.getenv("LLM_PROVIDER", "anthropic").strip().lower() or "none",
            "model": os.getenv("LLM_MODEL", "").strip(), "base_url": os.getenv("LLM_BASE_URL", "").strip(),
            "prompt_version": os.getenv("LLM_PROMPT_VERSION", DEFAULT_PROMPT_VERSION)}


def provider_name() -> str:
    return current_config()["provider"]


_CFG: dict = {}  # config for the call in progress


def _model(provider: str) -> str:
    m = _CFG.get("model") or DEFAULT_MODELS.get(provider)
    if not m:
        raise LLMUnavailable(f"Set a model name for provider '{provider}'.")
    return m


def _system() -> str:
    return _CFG.get("system") or SYSTEM_PROMPT


def _key(provider: str) -> str:
    """A key passed for this call only (e.g. the admin's 'Test' button), else the environment."""
    return _CFG.get("api_key") or os.getenv(KEY_VARS[provider], "")


def _call_anthropic(prompt: str) -> str:
    key = _key("anthropic")
    if not key and not os.getenv("ANTHROPIC_AUTH_TOKEN"):
        raise LLMUnavailable("ANTHROPIC_API_KEY is not set.")
    import anthropic

    client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
    resp = client.beta.messages.create(
        model=_model("anthropic"),
        max_tokens=16000,
        system=_system(),
        output_config={"effort": "low"},
        # On a policy decline, the API retries on a fallback model in the same call.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": prompt}],
    )
    if resp.stop_reason == "refusal":
        raise LLMUnavailable("The model declined this request.")
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def _call_openai(prompt: str) -> str:
    if not _key("openai"):
        raise LLMUnavailable("OPENAI_API_KEY is not set.")
    from openai import OpenAI

    resp = OpenAI(api_key=_key("openai")).responses.create(model=_model("openai"), instructions=_system(), input=prompt)
    return resp.output_text.strip()


def _call_gemini(prompt: str) -> str:
    key = _key("gemini") or os.getenv("GOOGLE_API_KEY", "")
    if not key:
        raise LLMUnavailable("GEMINI_API_KEY is not set.")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key)
    resp = client.models.generate_content(
        model=_model("gemini"),
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=_system()),
    )
    return (resp.text or "").strip()


def _call_openai_compatible(prompt: str) -> str:
    """Any server that speaks OpenAI's chat-completions protocol: Ollama, vLLM, LM Studio,
    llama.cpp server, OpenRouter, Groq, Together... Local servers usually need no key."""
    base_url = _CFG.get("base_url")
    if not base_url:
        raise LLMUnavailable("Set the server URL (base URL) for the OpenAI-compatible provider.")
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=_key("openai_compatible") or "not-needed",
                    timeout=120, max_retries=1)
    resp = client.chat.completions.create(
        model=_model("openai_compatible"),
        messages=[{"role": "system", "content": _system()}, {"role": "user", "content": prompt}],
    )
    return (resp.choices[0].message.content or "").strip()


PROVIDERS = {"anthropic": _call_anthropic, "openai": _call_openai, "gemini": _call_gemini,
             "openai_compatible": _call_openai_compatible}


def explain(facts: dict, provider: str | None = None, config: dict | None = None) -> dict:
    """Return a dict with "text" (what to show), "provider", "prompt_version", "error",
    "unsupported_numbers", "unsupported_case_ids", "fallback_used" and "llm_text_rejected".
    Never raises for LLM problems.

    The same checks run on every provider's reply. If the reply contains a number or a past-case
    id that is not in the facts, it is not shown: a fixed-template explanation built only from
    the facts is shown instead, and the rejected text is kept for review.
    """
    cfg = dict(config or current_config())
    if provider:
        cfg["provider"] = provider
    provider = (cfg.get("provider") or "none").lower()
    version = cfg.get("prompt_version") or DEFAULT_PROMPT_VERSION
    result = {"provider": provider, "prompt_version": version, "text": None, "unsupported_numbers": [],
              "unsupported_case_ids": [], "fallback_used": False, "llm_text_rejected": None, "error": None}
    try:
        cfg["system"] = load_prompt(version)
    except (ValueError, OSError) as e:
        result["error"] = f"Prompt version {version!r} not found: {e}"
        return result
    _CFG.clear()
    _CFG.update(cfg)
    if provider == "none":
        result["error"] = "LLM disabled (LLM_PROVIDER=none)."
        return result
    fn = PROVIDERS.get(provider)
    if fn is None:
        result["error"] = (f"Unknown LLM_PROVIDER '{provider}'. Use anthropic, openai, gemini, "
                           "openai_compatible or none.")
        return result
    prompt = "Facts:\n" + json.dumps(facts, indent=2, default=str)
    try:
        text = fn(prompt)
    except LLMUnavailable as e:
        result["error"] = str(e)
        return result
    except Exception as e:  # network, auth, rate limits: the predictor must keep working
        msg = f"{type(e).__name__}: {e}"
        key = _key(provider) if provider in KEY_VARS else ""
        result["error"] = msg.replace(key, "[key hidden]") if key else msg
        return result
    finally:
        _CFG.clear()
    result["unsupported_numbers"] = unsupported_numbers(text, facts)
    result["unsupported_case_ids"] = unsupported_case_ids(text, facts)
    if result["unsupported_numbers"] or result["unsupported_case_ids"] or not text:
        result["llm_text_rejected"] = text
        result["text"] = template_explanation(facts)
        result["fallback_used"] = True
    else:
        result["text"] = text
    return result


# ---------------- case-id check and template fallback ----------------
_CASE_ID = re.compile(r"\b(?:CASE|WO)-[A-Za-z0-9][A-Za-z0-9_-]*\b")


def unsupported_case_ids(text: str, facts: dict) -> list[str]:
    """Past-case ids in `text` that were not among the cases shown in the facts."""
    given = {str(c.get("case_id")) for c in facts.get("similar_past_cases") or []}
    return sorted({m.group(0) for m in _CASE_ID.finditer(text or "")} - given)


def template_explanation(facts: dict) -> str:
    """A plain explanation built only from the facts. Used when the AI is off, or its text
    failed a check. Every number is copied from the facts, so it always passes the number check."""
    mid = facts.get("machine_id", "?")
    if facts.get("alert"):
        head = f"Machine {mid} is flagged for attention."
    else:
        head = f"Machine {mid} is not flagged at the moment."
    if "failure_probability_within_horizon" in facts:
        head += (f" Failure probability within {facts.get('horizon_steps', 'the warning')} steps is "
                 f"{facts['failure_probability_within_horizon']}"
                 + (f" (alert threshold {facts['alert_threshold']})." if "alert_threshold" in facts else "."))
    elif "anomaly_percentile_vs_healthy" in facts:
        head += f" Anomaly percentile versus healthy operation is {facts['anomaly_percentile_vs_healthy']}."
    if facts.get("data_quality_mode"):
        head += f" Sensor data is degraded ({facts['data_quality_mode']}), so this is less certain."
    drivers = [d for d in facts.get("top_drivers") or [] if "z" in d and "sensor" in d]
    why = "; ".join(f"{d['sensor']} moved {d['z']} standard deviations from its baseline" for d in drivers[:3])
    checks = [f"- Inspect the parts measured by {d['sensor']}" for d in drivers[:2]]
    for c in (facts.get("similar_past_cases") or [])[:1]:
        checks.append(f"- Past case {c['case_id']} on machine {c['machine_id']} found: {c['failure_mode']}"
                      + (f" (action: {c['action']})" if c.get("action") else ""))
    if not checks:
        checks = ["- Inspect the machine and log what you find"]
    conf = (f"Predicted remaining life {facts['predicted_remaining_life_steps']} steps."
            if "predicted_remaining_life_steps" in facts else "No failure prediction is available for this site yet.")
    return (f"SUMMARY: {head}\nWHY: {why or 'no sensor moved far from its baseline'}\nCHECKS:\n"
            + "\n".join(checks) + f"\nCONFIDENCE: {conf} (Fixed-template text, not written by the AI.)")


# ---------------- number check ----------------
_NUM = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?(%?)")


def _fact_numbers(obj) -> list[float]:
    nums: list[float] = []
    if isinstance(obj, dict):
        for v in obj.values():
            nums += _fact_numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            nums += _fact_numbers(v)
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        nums.append(float(obj))
    elif isinstance(obj, str):
        nums += [float(m.group(0).rstrip("%")) for m in _NUM.finditer(obj)]
    return nums


def unsupported_numbers(text: str, facts: dict) -> list[str]:
    """Numbers in `text` that do not match any number in `facts`.

    A match allows rounding to the precision written in the text, absolute values
    (e.g. "dropped 0.5" for a change of -0.5), and probability <-> percent
    (0.83 <-> 83%). Integers 1-5 are ignored: they are list counts ("3 checks").
    Sensor names like s11 are not numbers (the regex skips digits glued to letters).
    """
    known = _fact_numbers(facts)
    known += [abs(k) for k in known] + [k * 100 for k in known if abs(k) <= 1] + [k / 100 for k in known]
    bad = []
    text = _CASE_ID.sub(" ", text)
    for m in _NUM.finditer(text):
        raw = m.group(0)
        val = float(raw.rstrip("%"))
        if raw.isdigit() and 1 <= val <= 5:
            continue
        decimals = len(raw.rstrip("%").split(".")[1]) if "." in raw else 0
        tol = 0.5 * 10 ** (-decimals) + 1e-9
        if not any(abs(abs(val) - abs(k)) <= tol for k in known):
            bad.append(raw)
    return bad
