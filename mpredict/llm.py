"""LLM explanation layer. Swappable provider via LLM_PROVIDER env var.

The LLM never decides whether an alert exists. It receives facts computed by the
ML model and turns them into a plain-language explanation and suggested checks.
Every number in its reply is checked against the input facts.
"""
from __future__ import annotations

import json
import os
import re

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

SYSTEM_PROMPT = """You are a maintenance assistant for industrial equipment.
You receive JSON facts produced by a machine-learning failure predictor. You explain them to a
maintenance technician.

Rules:
- Use only numbers that appear in the facts. Do not compute new numbers, percentages or dates.
- The model's prediction is authoritative. Do not raise, lower or dismiss the alert.
- If the facts are not enough to name a likely failure mode, say "insufficient data to name a failure mode".
- "drivers" are sensors that moved furthest from this machine's own baseline. They are not proven causes.
- Sensor names may be anonymous (s2, s7...). Do not invent what they physically measure unless
  the facts include a description.
- Be brief: at most 150 words.

Reply in exactly this format:
SUMMARY: <one or two sentences on health and urgency>
WHY: <which sensors moved and by how much, citing the facts>
CHECKS: <2 to 4 short inspection steps, as a bulleted list>
CONFIDENCE: <restate the model's failure probability and predicted remaining life from the facts>"""


class LLMUnavailable(RuntimeError):
    pass


def current_config() -> dict:
    """Provider settings: the admin's site settings if saved, else environment variables."""
    site = SiteSettings.load()
    if site is not None:
        return {"provider": (site.llm_provider or "none").lower(), "model": site.llm_model.strip(),
                "base_url": site.llm_base_url.strip()}
    return {"provider": os.getenv("LLM_PROVIDER", "anthropic").strip().lower() or "none",
            "model": os.getenv("LLM_MODEL", "").strip(), "base_url": os.getenv("LLM_BASE_URL", "").strip()}


def provider_name() -> str:
    return current_config()["provider"]


_CFG: dict = {}  # config for the call in progress


def _model(provider: str) -> str:
    m = _CFG.get("model") or DEFAULT_MODELS.get(provider)
    if not m:
        raise LLMUnavailable(f"Set a model name for provider '{provider}'.")
    return m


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
        system=SYSTEM_PROMPT,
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

    resp = OpenAI(api_key=_key("openai")).responses.create(model=_model("openai"), instructions=SYSTEM_PROMPT, input=prompt)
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
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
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
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
    )
    return (resp.choices[0].message.content or "").strip()


PROVIDERS = {"anthropic": _call_anthropic, "openai": _call_openai, "gemini": _call_gemini,
             "openai_compatible": _call_openai_compatible}


def explain(facts: dict, provider: str | None = None, config: dict | None = None) -> dict:
    """Return {"text", "provider", "unsupported_numbers", "error"}. Never raises for LLM problems.

    The same invented-number check runs on every provider's reply.
    """
    cfg = dict(config or current_config())
    if provider:
        cfg["provider"] = provider
    provider = (cfg.get("provider") or "none").lower()
    _CFG.clear()
    _CFG.update(cfg)
    result = {"provider": provider, "text": None, "unsupported_numbers": [], "error": None}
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
    result["text"] = text
    result["unsupported_numbers"] = unsupported_numbers(text, facts)
    return result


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
