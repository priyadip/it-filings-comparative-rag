"""Provider-agnostic structured LLM calls.

Two libraries do the heavy lifting so that this module contains no
platform-specific branches:

  * **LiteLLM** speaks one OpenAI-shaped protocol to ~100 backends, so Groq,
    Google AI Studio, NVIDIA NIM, OpenRouter, Anthropic, Bedrock or an
    OpenAI-compatible vLLM server are all just a model string from YAML.
  * **Instructor** validates the reply against a Pydantic model and re-prompts
    the model with the validation error when it fails, so the grounding
    invariants in `online/schemas.py` are enforced on every call.

The only non-LiteLLM backend is `runtime: local`, which runs a model in this
process (see `online/llm/local_runtime.py`). It implements the same call
signature, so callers cannot tell the difference.

Everything a provider needs - model id, key env var, reasoning behaviour,
token budget, rate limits - comes from `config/providers.yaml`.
"""
from __future__ import annotations

import os
import re
import time
from typing import TypeVar

from pydantic import BaseModel

from online import settings as S
from online.settings import Provider

T = TypeVar("T", bound=BaseModel)

_clients: dict[str, object] = {}


class LLMError(RuntimeError):
    """No provider could return a schema-valid answer."""


# --------------------------------------------------------------- retry policy
_RETRY_AFTER_RE = re.compile(
    r"(?:try again in|retry[-_ ]?after[\"':= ]+)\s*"
    r"(?:(\d+)\s*m)?\s*(?:([\d.]+)\s*s)?",
    re.I,
)


def retry_after_seconds(text: str) -> float | None:
    """How long the server asked us to wait, if it said so."""
    m = _RETRY_AFTER_RE.search(text)
    if not m or not (m.group(1) or m.group(2)):
        return None
    return float(m.group(1) or 0) * 60 + float(m.group(2) or 0)


def is_transient(text: str) -> bool:
    return any(s in text for s in ("429", "500", "502", "503", "UNAVAILABLE",
                                   "overloaded", "rate_limit", "Rate limit",
                                   "RESOURCE_EXHAUSTED"))


def is_quota_exhausted_for_the_day(text: str) -> bool:
    """A per-day cap cannot be waited out inside a run - fail over instead."""
    t = text.lower()
    return any(s in t for s in ("per day", "tpd", "requests per day", "daily limit"))


# ------------------------------------------------------------------- backends
def _litellm_client():
    """One Instructor client over LiteLLM, reused for every hosted provider."""
    if "litellm" not in _clients:
        # Use the bundled pricing table instead of fetching one from GitHub on
        # every start: the fetch timed out here, and no outbound request should
        # be needed just to construct a client.
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        import instructor
        import litellm

        litellm.drop_params = True       # ignore params a given backend lacks
        litellm.suppress_debug_info = True
        litellm.telemetry = False
        _clients["litellm"] = instructor.from_litellm(
            litellm.completion, mode=instructor.Mode.JSON
        )
    return _clients["litellm"]


def _call_hosted(p: Provider, messages: list[dict], response_model: type[T],
                 max_retries: int) -> T:
    kwargs: dict = {
        "model": p.model,
        "messages": messages,
        "response_model": response_model,
        "max_retries": max_retries,
        "max_tokens": p.max_output_tokens,
        "temperature": S.TEMPERATURE,
    }
    if p.api_key():
        kwargs["api_key"] = p.api_key()
    if p.reasoning and p.reasoning_effort:
        kwargs["reasoning_effort"] = p.reasoning_effort
    kwargs.update(p.extra or {})
    return _litellm_client().chat.completions.create(**kwargs)


def _call_local(p: Provider, messages: list[dict], response_model: type[T],
                max_retries: int) -> T:
    from online.llm.local_runtime import generate_structured

    return generate_structured(p, messages, response_model, max_retries=max_retries)


# --------------------------------------------------------------------- public
def structured(system: str, user: str, response_model: type[T],
               max_tokens: int | None = None, max_retries: int = 2,
               order: list[str] | None = None) -> tuple[T, str]:
    """Return (validated model instance, provider name).

    Instructor handles schema validation and repair *within* a provider; this
    loop handles a provider being unavailable. A rate-limited call waits for as
    long as the server asks rather than failing fast: an earlier version slept
    1.5-3s against a 60-second token window, and the resulting error was scored
    by the evaluation as an honest refusal, which silently corrupted a whole run.
    """
    names = order if order is not None else S.ORDER
    errors: list[str] = []

    for name in names:
        p = S.PROVIDERS.get(name)
        if p is None:
            errors.append(f"{name}: not defined in config/providers.yaml")
            continue
        ok, why = p.is_usable()
        if not ok:
            errors.append(f"{name}: {why}")
            continue

        provider = p if max_tokens is None else Provider(
            **{**p.__dict__, "max_output_tokens": max(max_tokens, 1)}
        )
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]

        for attempt in range(S.ATTEMPTS_PER_PROVIDER):
            try:
                fn = _call_local if provider.runtime == "local" else _call_hosted
                return fn(provider, messages, response_model, max_retries), name
            except Exception as e:  # noqa: BLE001
                text = str(e)
                errors.append(f"{name}: {type(e).__name__}: {text[:150]}")
                if is_quota_exhausted_for_the_day(text):
                    break
                wait = retry_after_seconds(text)
                last = attempt + 1 >= S.ATTEMPTS_PER_PROVIDER
                if wait is not None and not last:
                    time.sleep(min(wait + 1.0, S.MAX_RETRY_WAIT_SECONDS))
                    continue
                if is_transient(text) and not last:
                    time.sleep(min(S.RETRY_BASE_SECONDS * (2 ** attempt),
                                   S.MAX_RETRY_WAIT_SECONDS))
                    continue
                break

    raise LLMError("all providers failed -> " + " | ".join(errors))


def describe_providers() -> str:
    lines = [f"order: {' -> '.join(S.ORDER)}"]
    for name in S.ORDER:
        p = S.PROVIDERS[name]
        ok, why = p.is_usable()
        limits = []
        if p.tokens_per_minute:
            limits.append(f"{p.tokens_per_minute:,} tok/min")
        if p.tokens_per_day:
            limits.append(f"{p.tokens_per_day:,} tok/day")
        lines.append(
            f"  {name:8s} runtime={p.runtime:8s} model={p.model:38s} "
            f"{'ready' if ok else 'UNUSABLE: ' + why}"
            + (f"  [{', '.join(limits)}]" if limits else "  [no quota]")
        )
    return "\n".join(lines)


if __name__ == "__main__":
    from online.schemas import GroundedAnswer

    print(describe_providers())
    out, prov = structured(
        "Answer only from the SOURCES. Quote verbatim and cite the source id.",
        # A fictional fixture on purpose: this checks the transport and the
        # schema, so it must not depend on the corpus or go stale with it.
        "SOURCES\n-------\n[S1] company=Acme Technologies | PDF page 42\n"
        "(In ` crore)\n|Revenue from operations|1,23,456|1,11,111|\n\n"
        "QUESTION\n--------\nWhat was revenue from operations?",
        GroundedAnswer,
    )
    grounded = (not out.not_found) and out.citations and "1,23,456" in out.citations[0].quote
    print(f"\nprovider={prov}  schema_valid=True  grounded={'yes' if grounded else 'CHECK'}")
    print(out.model_dump_json(indent=2))
