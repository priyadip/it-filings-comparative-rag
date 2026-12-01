"""Local, in-process LLM: the backstop when every hosted provider is out of quota.

Why this exists at all: both API keys hit their daily token caps during this
build, mid-evaluation. A system whose question box dies with a free-tier quota
is not much use in a demo, so `local` is the last entry in the provider order
and needs no key, no network and no allowance.

Model choice is measured against this machine rather than assumed. The GPU has
50.8 GB of VRAM, so **Qwen2.5-14B-Instruct at bfloat16 (~28 GB)** fits
comfortably alongside bge-m3 and the cross-encoder, and follows a JSON schema
far more reliably than the 0.5B/1.5B models that were already cached - which
matters here, because the answer contract is a validated Pydantic object, not
free text. Set `RAG_LOCAL_MODEL` to use something else.

Structured output is produced the same way as for a hosted provider: ask for
JSON, validate with Pydantic, and on a validation error re-prompt the model with
that error. Instructor cannot wrap a raw `transformers` pipeline, so the repair
loop is implemented here against the same `response_model` contract.
"""
from __future__ import annotations

import json
import re
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from online.settings import Provider

T = TypeVar("T", bound=BaseModel)

_loaded: dict[str, Any] = {}


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load(provider: Provider):
    """Load (and cache) the local model and tokenizer."""
    key = f"local::{provider.model}"
    if key not in _loaded:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                 "float32": torch.float32}.get(provider.dtype or "bfloat16", torch.bfloat16)
        tok = AutoTokenizer.from_pretrained(provider.model)
        model = AutoModelForCausalLM.from_pretrained(
            provider.model, dtype=dtype, device_map=_device(),
        )
        model.eval()
        _loaded[key] = (tok, model)
    return _loaded[key]


def _extract_json(text: str) -> dict:
    """Pull the first complete JSON object out of a reply."""
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.S)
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
                    return json.loads(t[start:i + 1])
                except Exception:  # noqa: BLE001
                    start = None
    raise ValueError(f"no JSON object in reply: {text[:200]}")


def _schema_hint(response_model: type[T]) -> str:
    schema = response_model.model_json_schema()
    return (
        "Reply with ONE JSON object and nothing else - no prose, no code fences.\n"
        "It must validate against this JSON Schema:\n"
        + json.dumps(schema, indent=1)
    )


def generate(provider: Provider, messages: list[dict], max_new_tokens: int | None = None) -> str:
    tok, model = load(provider)
    import torch

    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens or provider.max_output_tokens,
            do_sample=False,                 # greedy: reproducible, and we want
            temperature=None,                # the schema followed, not variety
            top_p=None,
            top_k=None,
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def generate_structured(provider: Provider, messages: list[dict],
                        response_model: type[T], max_retries: int = 2) -> T:
    """Validated structured output, with the same repair loop Instructor gives us."""
    convo = list(messages)
    convo[0] = {"role": "system",
                "content": convo[0]["content"] + "\n\n" + _schema_hint(response_model)}

    last_error = ""
    for attempt in range(max_retries + 1):
        reply = generate(provider, convo)
        try:
            return response_model.model_validate(_extract_json(reply))
        except (ValidationError, ValueError) as e:
            last_error = str(e)[:600]
            if attempt == max_retries:
                break
            # feed the validation error back, exactly as Instructor would
            convo += [
                {"role": "assistant", "content": reply[:2000]},
                {"role": "user",
                 "content": f"That reply was invalid:\n{last_error}\n"
                            "Return corrected JSON only."},
            ]
    raise ValueError(f"local model did not produce valid {response_model.__name__}: {last_error}")


if __name__ == "__main__":
    from online.schemas import GroundedAnswer
    from online.settings import PROVIDERS

    p = PROVIDERS["local"]
    print(f"loading {p.model} ({p.dtype}) ...")
    out = generate_structured(
        p,
        [{"role": "system",
          "content": "Answer only from the SOURCES. Quote verbatim and cite the source id."},
         {"role": "user",
          "content": "SOURCES\n[S1] company=Acme Technologies | PDF page 42\n(In ` crore)\n"
                     "|Revenue from operations|1,23,456|1,11,111|\n\n"
                     "QUESTION\nWhat was revenue from operations?"}],
        GroundedAnswer,
    )
    print(out.model_dump_json(indent=2))
