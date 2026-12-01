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
import sys
import time
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import GEMINI_MODEL, GROQ_MODEL, LLM_ORDER  # noqa: E402

T = TypeVar("T", bound=BaseModel)
_clients: dict[str, object] = {}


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
               attempts_per_provider: int = 2) -> tuple[T, str]:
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
                    out = _gemini_client().chat.completions.create(
                        model=GEMINI_MODEL,
                        messages=messages,
                        response_model=response_model,
                        max_retries=max_retries,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                return out, name
            except Exception as e:  # noqa: BLE001
                msg = f"{name}: {type(e).__name__}: {str(e)[:160]}"
                errors.append(msg)
                transient = any(
                    s in str(e) for s in ("503", "429", "500", "502", "UNAVAILABLE", "overloaded")
                )
                if transient and attempt + 1 < attempts_per_provider:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
    raise LLMError("all providers failed -> " + " | ".join(errors))


if __name__ == "__main__":
    from schemas import MetricExtraction

    out, prov = structured(
        "You extract one metric from the SOURCES. Use nothing else.",
        "SOURCES\n[S1] company=Infosys | PDF page 287\n"
        "|Revenue from operations|2.18|1,78,650|1,62,990|\n(In ` crore)\n\n"
        "METRIC: consolidated revenue from operations, FY2026",
        MetricExtraction,
        max_tokens=1500,
    )
    print(f"provider={prov}\n{out.model_dump_json(indent=2)}")
