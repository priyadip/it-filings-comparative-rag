"""Structured LLM access: Instructor + Pydantic, with provider failover.

Why Instructor rather than "ask for JSON and parse it":
  * the response is validated against a Pydantic model before we ever see it,
    and on failure Instructor re-prompts the model with the validation error,
    so a malformed or self-contradictory answer gets repaired instead of
    silently degrading into a refusal;
  * the grounding rules that can be expressed as invariants live in
    src/schemas.py as validators (an answer must cite a source; a `not_found`
    answer may not also carry prose), so they are enforced on every call
    rather than re-checked ad hoc at each call site.

Providers, in order:
  1. Groq  `openai/gpt-oss-120b`  - 131k context, fast, reliable on this key.
     It is a reasoning model, so the token budget must be generous or the
     content comes back empty.
  2. Gemini `gemini-3-flash-preview` - fallback. Two traps, both hit during
     the build: the google-genai SDK defaults to API version v1 where this
     model is a 404, so v1beta is pinned explicitly; and the newer flash
     models (3.8, 3.5, flash-latest) answer HTTP 503 on this key.
"""
from __future__ import annotations
import os
import re
import sys
import time
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import GEMINI_MODEL, GROQ_MODEL, LLM_ORDER  # noqa: E402

T = TypeVar("T", bound=BaseModel)
_clients: dict[str, object] = {}

GEMINI_MIN_OUTPUT_TOKENS = 16000   # thinking + JSON must both fit
RETRY_BASE = 20.0          # seconds; the Groq token window is per MINUTE
MAX_RETRY_WAIT = 90.0      # cap, so a run cannot hang on one question

_RETRY_AFTER_RE = re.compile(
    r"(?:try again in|retry[- ]after[\"':= ]+)\s*"
    r"(?:(\d+)\s*m)?\s*(?:([\d.]+)\s*s)?", re.I)


def _retry_after_seconds(text: str) -> float | None:
    """Seconds the server asked us to wait, from its message or header."""
    m = _RETRY_AFTER_RE.search(text)
    if not m or not (m.group(1) or m.group(2)):
        return None
    mins = float(m.group(1) or 0)
    secs = float(m.group(2) or 0)
    return mins * 60 + secs


def _is_transient(text: str) -> bool:
    return any(s in text for s in ("429", "500", "502", "503", "UNAVAILABLE",
                                   "overloaded", "rate_limit", "Rate limit"))


def _is_daily_exhausted(text: str) -> bool:
    """A per-DAY quota cannot be waited out inside a run; fail over instead."""
    t = text.lower()
    return "per day" in t or "tpd" in t or "requests per day" in t


class LLMError(RuntimeError):
    pass


def _groq_client():
    if "groq" not in _clients:
        import groq
        import instructor
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise LLMError("GROQ_API_KEY not set")
        # Mode.JSON, not Mode.TOOLS. With tool-calling, Groq validates the
        # arguments against the schema server-side and returns HTTP 400
        # ("missing properties: 'source_id', 'quote'") when the model
        # improvises field names - which it did, emitting {"source": ...,
        # "detail": ...}. That rejection happens before Instructor sees the
        # output, so its repair loop never runs. In JSON mode the validation
        # is Pydantic's, client-side, so a malformed answer is re-prompted
        # with the actual validation error and fixed.
        _clients["groq"] = instructor.from_groq(
            groq.Groq(api_key=key), mode=instructor.Mode.JSON
        )
    return _clients["groq"]


def _gemini_client():
    if "gemini" not in _clients:
        import instructor
        from google import genai
        from google.genai import types
        key = os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise LLMError("GOOGLE_API_KEY not set")
        client = genai.Client(
            api_key=key,
            # gemini-3-flash-preview only exists on v1beta; the SDK defaults to v1
            http_options=types.HttpOptions(api_version="v1beta"),
        )
        _clients["gemini"] = instructor.from_genai(
            client, mode=instructor.Mode.GENAI_STRUCTURED_OUTPUTS
        )
    return _clients["gemini"]


def structured(system: str, user: str, response_model: type[T], max_tokens: int = 3000,
               temperature: float = 0.0, max_retries: int = 2,
               attempts_per_provider: int = 3) -> tuple[T, str]:
    """Return (validated model instance, provider name).

    Instructor handles schema validation and re-prompting inside a provider;
    this loop handles the provider being down.
    """
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    errors: list[str] = []
    for name in LLM_ORDER:
        for attempt in range(attempts_per_provider):
            try:
                if name == "groq":
                    out = _groq_client().chat.completions.create(
                        model=GROQ_MODEL,
                        messages=messages,
                        response_model=response_model,
                        max_retries=max_retries,
                        max_completion_tokens=max_tokens,
                        temperature=temperature,
                        reasoning_effort="low",
                    )
                else:
                    # gemini-3-flash is a thinking model: its reasoning is billed
                    # against maxOutputTokens, so a budget sized for the JSON
                    # alone truncates mid-object and Instructor raises
                    # IncompleteOutputException. Give it generous headroom.
                    out = _gemini_client().chat.completions.create(
                        model=GEMINI_MODEL,
                        messages=messages,
                        response_model=response_model,
                        max_retries=max_retries,
                        max_tokens=max(max_tokens, GEMINI_MIN_OUTPUT_TOKENS),
                        temperature=temperature,
                    )
                return out, name
            except Exception as e:  # noqa: BLE001
                text = str(e)
                errors.append(f"{name}: {type(e).__name__}: {text[:160]}")

                # A rate-limited call must WAIT, not fail. An earlier version
                # slept 1.5-3s and gave up, but the Groq token window takes 60s
                # to reset and the server asks for up to `retry-after: 185`.
                # The resulting LLMError was scored by the evaluation as a
                # refusal, indistinguishable from an honest abstention - which
                # silently corrupted a whole eval run.
                if _is_daily_exhausted(text):
                    break                      # no amount of waiting helps today
                wait = _retry_after_seconds(text)
                if wait is not None and attempt + 1 < attempts_per_provider:
                    time.sleep(min(wait + 1.0, MAX_RETRY_WAIT))
                    continue
                if _is_transient(text) and attempt + 1 < attempts_per_provider:
                    time.sleep(min(RETRY_BASE * (2 ** attempt), MAX_RETRY_WAIT))
                    continue
                break
    raise LLMError("all providers failed -> " + " | ".join(errors))


if __name__ == "__main__":
    # Connectivity + schema-validation check: is a provider reachable, and does
    # it return something that satisfies the Pydantic contract?
    #
    # It deliberately does NOT reuse the metric-extraction prompt. An earlier
    # version did, with a stripped-down system prompt, and the model duly
    # reported the P&L table's "Note No." column (2.18) as the revenue figure -
    # so a perfectly healthy system looked broken. The production prompt in
    # metrics_extract.py names that trap explicitly and the V1-V5 checks catch
    # it; reproducing it in a smoke test only misleads whoever runs it.
    from schemas import GroundedAnswer

    out, prov = structured(
        "Answer only from the SOURCES. Quote verbatim and cite the source id.",
        "SOURCES\n-------\n[S1] company=Infosys | PDF page 287\n"
        "(In ` crore)\n|Revenue from operations|1,78,650|1,62,990|\n\n"
        "QUESTION\n--------\nWhat was revenue from operations?",
        GroundedAnswer,
        max_tokens=2500,
    )
    ok = (not out.not_found) and out.citations and "1,78,650" in out.citations[0].quote
    print(f"provider={prov}  schema_valid=True  grounded={'yes' if ok else 'CHECK'}")
    print(out.model_dump_json(indent=2))
