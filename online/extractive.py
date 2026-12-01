"""No-LLM fallback for R2: extractive answers with citations.

The brief allows for this explicitly ("If not: R2 can still be met with keyword
search plus extractive answers and citations"), and it stopped being
hypothetical the moment both API providers hit their daily token quotas
mid-evaluation. Without it the whole question box dies with the quota.

How it works: no generation at all. Sentences (and markdown table rows) are
scored against the question by term overlap, with a bonus for carrying a number
when the question asks for one, and the best few are returned **verbatim** as
the answer. Because every returned span is copied out of a retrieved chunk, the
same quote verification that polices the LLM path passes by construction, and
the citation is the chunk's own page.

This is strictly less fluent than the LLM path and never synthesises or
compares - it is labelled as extractive wherever it is shown, so nobody
mistakes a quoted sentence for an analysis.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import re
import sys
from pathlib import Path

from offline.bm25 import tokenize

NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
ASKS_NUMBER = re.compile(
    r"\b(how many|how much|what was|what is|revenue|margin|attrition|headcount|"
    r"employees|rate|percentage|number|total|crore|million|growth)\b", re.I)


def split_spans(text: str) -> list[str]:
    """Sentences for prose; whole rows for markdown tables."""
    spans: list[str] = []
    for line in text.splitlines():
        ln = line.strip()
        if not ln:
            continue
        if ln.startswith("|"):
            if set(ln) <= set("|-: "):      # separator row
                continue
            spans.append(ln)
        else:
            for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", ln):
                s = s.strip()
                if len(s) >= 25:
                    spans.append(s)
    return spans


def score_span(span: str, q_terms: set[str], want_number: bool) -> float:
    st = tokenize(span)
    if not st:
        return 0.0
    hits = sum(1 for t in set(st) if t in q_terms)
    if not hits:
        return 0.0
    # overlap, length-normalised so a long row cannot win on breadth alone
    score = hits / (len(q_terms) or 1) + 0.35 * hits / (len(set(st)) ** 0.5)
    if want_number and NUM_RE.search(span):
        score += 0.6
    return score


def extractive_answer(question: str, chunks: list[dict], max_spans: int = 4) -> dict:
    """-> {'spans': [{'quote','source_id','company','pdf_page',...}], 'answer': str}"""
    q_terms = set(tokenize(question))
    want_number = bool(ASKS_NUMBER.search(question))

    scored: list[tuple[float, int, str]] = []
    for n, c in enumerate(chunks, 1):
        for span in split_spans(c["text"]):
            s = score_span(span, q_terms, want_number)
            if s > 0:
                scored.append((s, n, span))
    scored.sort(key=lambda x: -x[0])

    picked, seen_pages, spans = [], set(), []
    for s, n, span in scored:
        c = chunks[n - 1]
        key = (c["company"], c["pdf_page"])
        # spread across companies/pages so a comparison is not all one report
        if key in seen_pages and len(picked) >= 2:
            continue
        if any(span[:60] == p[:60] for p in spans):
            continue
        picked.append((s, n, span))
        spans.append(span)
        seen_pages.add(key)
        if len(picked) >= max_spans:
            break

    out_spans = []
    for s, n, span in picked:
        c = chunks[n - 1]
        out_spans.append({
            "source_id": f"S{n}", "quote": span.strip(), "score": round(s, 3),
            "company": c["company"], "report_title": c["report_title"],
            "pdf_page": c["pdf_page"], "printed_page": c.get("printed_page"),
        })
    if not out_spans:
        return {"spans": [], "answer": ""}

    body = "\n".join(f"- {sp['company']} (PDF p.{sp['pdf_page']}): \"{sp['quote']}\""
                     for sp in out_spans)
    answer = ("Extractive answer — no language model was available, so these passages are "
              "quoted verbatim from the reports rather than summarised:\n" + body)
    return {"spans": out_spans, "answer": answer}
