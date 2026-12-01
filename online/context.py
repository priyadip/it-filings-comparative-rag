"""Prompt context assembly: numbered SOURCES within a character budget.

Lives apart from `answer.py` because the metric extractor needs it too, and
having that module import from the answerer created a circular import once a
third module joined in.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from offline.settings import CONTEXT_CHAR_BUDGET, CONTEXT_CHUNK_CHARS


def build_context(chunks: list[dict], max_total_chars: int = CONTEXT_CHAR_BUDGET,
                  max_chunk_chars: int = CONTEXT_CHUNK_CHARS) -> str:
    """Numbered sources, within a character budget.

    The budget is not cosmetic. The Groq key used here is rate-limited to
    8,000 tokens per MINUTE (`x-ratelimit-limit-tokens: 8000`), and 12 untrimmed
    passages came to roughly 7k tokens - so each question consumed almost the
    whole per-minute allowance and the SDK sat waiting for the window to reset,
    at about 2.5 minutes per call. Trimming to this budget keeps several calls
    per minute available and loses nothing: the passages are already ranked, so
    what gets cut is the tail the cross-encoder liked least.
    """
    parts, used = [], 0
    for n, c in enumerate(chunks, 1):
        pp = f" (printed page {c['printed_page']})" if c.get("printed_page") else ""
        head = (f"[S{n}] company={c['company']} | report={c['report_title']} ({c['fiscal_year']}) | "
                f"PDF page {c['pdf_page']}{pp} | section={c['section'] or '-'} | type={c['kind']}\n")
        body = c["text"]
        if len(body) > max_chunk_chars:
            body = body[:max_chunk_chars] + "\n…[truncated]"
        block = head + body + "\n"
        if used + len(block) > max_total_chars and parts:
            break
        parts.append(block)
        used += len(block)
    return "\n".join(parts)


# ------------------------------------------------------------------------- answer
