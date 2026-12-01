"""LLM access with automatic provider failover.

Groq `openai/gpt-oss-120b` is primary: 131k context, fast, and it was the only
chat model reliably available on the free tier during the build. Gemini
`gemini-3-flash-preview` is the fallback (the newer gemini-3.5/3.8 flash
endpoints returned HTTP 503 "high demand" on this key, so they are not used).

Note on gpt-oss: it is a reasoning model and spends tokens on hidden reasoning,
so `max_completion_tokens` must be generous or `content` comes back empty.
"""
from __future__ import annotations
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import GEMINI_MODEL, GROQ_MODEL, LLM_ORDER  # noqa: E402

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"


class LLMError(RuntimeError):
    pass


# Groq sits behind Cloudflare, which rejects the default "Python-urllib/x.y"
# User-Agent with HTTP 403 error code 1010. A generic client UA is required.
UA = "annual-report-rag/1.0"


def _post(url: str, payload: dict, headers: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(
        url,
        json.dumps(payload).encode(),
        {**headers, "Content-Type": "application/json", "User-Agent": UA},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _groq(system: str, user: str, max_tokens: int, temperature: float) -> str:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise LLMError("GROQ_API_KEY not set")
    d = _post(
        GROQ_URL,
        {
            "model": GROQ_MODEL,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_completion_tokens": max_tokens,
            "temperature": temperature,
            "reasoning_effort": "low",
        },
        {"Authorization": f"Bearer {key}"},
    )
    return (d["choices"][0]["message"].get("content") or "").strip()


def _gemini(system: str, user: str, max_tokens: int, temperature: float) -> str:
    key = os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise LLMError("GOOGLE_API_KEY not set")
    d = _post(
        GEMINI_URL.format(m=GEMINI_MODEL),
        {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature},
        },
        {"x-goog-api-key": key},
    )
    parts = (d.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts).strip()


PROVIDERS = {"groq": _groq, "gemini": _gemini}


def chat(system: str, user: str, max_tokens: int = 2500, temperature: float = 0.0,
         attempts: int = 2) -> tuple[str, str]:
    """Return (text, provider_used). Tries each provider, retrying transient errors."""
    errors = []
    for name in LLM_ORDER:
        fn = PROVIDERS[name]
        for a in range(attempts):
            try:
                txt = fn(system, user, max_tokens, temperature)
                if txt:
                    return txt, name
                errors.append(f"{name}: empty response")
            except urllib.error.HTTPError as e:
                body = e.read().decode()[:200] if hasattr(e, "read") else ""
                errors.append(f"{name}: HTTP {e.code} {body}")
                if e.code in (429, 500, 502, 503) and a + 1 < attempts:
                    time.sleep(1.5 * (a + 1))
                    continue
                break
            except Exception as e:  # noqa: BLE001
                errors.append(f"{name}: {type(e).__name__} {e}")
                if a + 1 < attempts:
                    time.sleep(1.0)
                    continue
                break
    raise LLMError("all providers failed -> " + " | ".join(errors))


def extract_json(text: str) -> dict:
    """Robust JSON extraction: handles code fences and leading prose."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)
    try:
        return json.loads(t)
    except Exception:  # noqa: BLE001
        pass
    depth, start = 0, None
    for i, ch in enumerate(t):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    return json.loads(t[start: i + 1])
                except Exception:  # noqa: BLE001
                    start = None
    raise ValueError(f"no JSON object found in: {text[:300]}")


if __name__ == "__main__":
    txt, prov = chat("You are terse.", "Reply with exactly: READY", max_tokens=800)
    print(f"{prov}: {txt!r}")
