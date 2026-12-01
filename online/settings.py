"""Online-stage settings: LLM providers and guardrail parameters, from YAML.

No provider name is hard-coded in any `online/` module. A provider is a YAML
entry (`config/providers.yaml`) with a LiteLLM model string, the environment
variable holding its key, and whatever limits and quirks it has. Swapping Groq
for NVIDIA NIM, OpenRouter or a local vLLM server is a config edit.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from offline.settings import load_yaml

_p = load_yaml("providers")
_g = load_yaml("guardrails")

DEFAULTS: dict[str, Any] = _p.get("defaults", {})
TEMPERATURE = float(DEFAULTS.get("temperature", 0.0))
MAX_OUTPUT_TOKENS = int(DEFAULTS.get("max_output_tokens", 3500))
ATTEMPTS_PER_PROVIDER = int(DEFAULTS.get("attempts_per_provider", 3))
RETRY_BASE_SECONDS = float(DEFAULTS.get("retry_base_seconds", 20))
MAX_RETRY_WAIT_SECONDS = float(DEFAULTS.get("max_retry_wait_seconds", 90))


@dataclass(frozen=True)
class Provider:
    """One backend, described entirely by configuration."""

    name: str
    model: str
    runtime: str = "litellm"          # "litellm" (hosted) or "local" (in-process)
    api_key_env: str | None = None
    reasoning: bool = False
    reasoning_effort: str | None = None
    max_output_tokens: int = MAX_OUTPUT_TOKENS
    structured_mode: str = "json"
    dtype: str | None = None
    limits: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    @property
    def tokens_per_minute(self) -> int | None:
        v = self.limits.get("tokens_per_minute")
        return int(v) if v else None

    @property
    def tokens_per_day(self) -> int | None:
        v = self.limits.get("tokens_per_day")
        return int(v) if v else None

    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) if self.api_key_env else None

    def is_usable(self) -> tuple[bool, str]:
        if self.runtime == "local":
            return True, ""
        if self.api_key_env and not self.api_key():
            return False, f"{self.api_key_env} not set"
        return True, ""


def _build(name: str, raw: dict) -> Provider:
    known = {
        "model", "runtime", "api_key_env", "reasoning", "reasoning_effort",
        "max_output_tokens", "structured_mode", "dtype", "limits", "extra", "notes",
    }
    kwargs = {k: v for k, v in raw.items() if k in known and v is not None}
    kwargs.setdefault("max_output_tokens", MAX_OUTPUT_TOKENS)
    if "model" not in kwargs:
        raise ValueError(f"provider {name!r} has no `model` in config/providers.yaml")
    return Provider(name=name, **kwargs)


PROVIDERS: dict[str, Provider] = {
    name: _build(name, raw or {}) for name, raw in (_p.get("providers") or {}).items()
}

# RAG_LLM_ORDER overrides the YAML order. Set it to "local" to run with no
# network at all, or to "" to exercise the extractive fallback.
_env_order = os.environ.get("RAG_LLM_ORDER")
if _env_order is not None:
    ORDER = [p.strip() for p in _env_order.split(",") if p.strip()]
else:
    ORDER = list(_p.get("order") or PROVIDERS.keys())
ORDER = [p for p in ORDER if p in PROVIDERS]

# Allow overriding just the local model without editing YAML.
if "local" in PROVIDERS and os.environ.get("RAG_LOCAL_MODEL"):
    _loc = PROVIDERS["local"]
    PROVIDERS["local"] = Provider(**{**_loc.__dict__, "model": os.environ["RAG_LOCAL_MODEL"]})

# ------------------------------------------------------------------- guardrails
ABSTAIN_RERANK_SCORE = float(_g["abstain"]["rerank_logit_threshold"])
MIN_QUOTE_CHARS = int(_g["quote_verification"]["min_quote_chars"])
TOKEN_OVERLAP_THRESHOLD = float(_g["quote_verification"]["token_overlap_threshold"])
SCOPE_MODE: str = _g["scope"].get("mode", "allowlist")
NON_ENTITY_TERMS: set[str] = {t.lower() for t in _g["scope"]["non_entity_terms"]}
YEAR_MIN = int(_g["period"]["min_fiscal_year"])
YEAR_MAX = int(_g["period"]["max_fiscal_year"])
