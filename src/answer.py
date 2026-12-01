"""Stage 5 - grounded answering with verified citations and honest refusal.

Three independent guards stand between the retriever and the user:

  G1  Pre-LLM abstention.  If the best cross-encoder score for the question is
      below ABSTAIN_RERANK_SCORE, nothing in the corpus is plausibly relevant
      and we refuse before spending a token.

  G2  Quote verification.  The model must return, for every claim, a verbatim
      quote plus the source id it came from. Each quote is checked against the
      text of that chunk (whitespace/markup-normalised, with a token-overlap
      fallback for minor re-wrapping). Unverifiable citations are dropped.

  G3  Fail-closed.  If no citation survives G2, the answer is replaced by
      "not found in the reports" even if the model produced confident prose.
      An answer that cannot be traced to a page is treated as no answer.
"""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ABSTAIN_RERANK_SCORE, CONTEXT_TOP  # noqa: E402
import llm  # noqa: E402
from retriever import Retriever, citation_of  # noqa: E402

NOT_FOUND_MSG = (
    "Not found in the reports. The retrieved pages of the annual reports in scope do not "
    "contain evidence that answers this question."
)

SYSTEM = """You answer questions about Indian IT companies using ONLY the numbered SOURCES provided.

Hard rules:
1. Use nothing but the SOURCES. No outside knowledge, no memory of these companies, no estimates.
2. Every factual claim must be supported by a verbatim quote copied character-for-character from a SOURCE.
3. If the SOURCES do not contain the answer, you MUST set "not_found": true. Partial evidence is not an answer.
   Do not substitute a related number for the one asked about.
4. Never compute a figure that is not printed in the SOURCES, except a difference or ratio between
   figures you quote; if you do that, mark it "derived" and quote both inputs.
5. If figures are not like-for-like (different currency, unit, fiscal period, or standalone vs
   consolidated), say so explicitly in "caveats" instead of comparing them silently.

Reply with ONLY a JSON object:
{
  "not_found": false,
  "answer": "concise answer in prose; attach [S1]-style markers to each claim",
  "citations": [{"source_id": "S1", "quote": "exact text copied from S1", "supports": "what this proves"}],
  "per_company": [{"company": "Infosys", "value": "as printed, with unit", "source_id": "S1"}],
  "caveats": ["comparability or coverage warnings; empty list if none"]
}
For "not_found": true, set "answer" to "" and "citations" to [].
"per_company" is only for questions comparing companies; otherwise use [].
Output raw JSON, no code fences, no commentary."""


# --------------------------------------------------------------------------- utils
def _norm(s: str) -> str:
    s = re.sub(r"[*_`|]+", " ", s.lower())
    s = re.sub(r"[‐-―−]", "-", s)
    s = s.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip()


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9.%]+", _norm(s))


def verify_quote(quote: str, chunk_text: str) -> tuple[bool, str]:
    """Exact (normalised) containment, else high token overlap."""
    q, t = _norm(quote), _norm(chunk_text)
    if len(q) < 8:
        return False, "quote too short"
    if q in t:
        return True, "exact"
    qt = _tokens(quote)
    if not qt:
        return False, "empty quote"
    tt = set(_tokens(chunk_text))
    overlap = sum(1 for w in qt if w in tt) / len(qt)
    if overlap >= 0.85:
        return True, f"overlap {overlap:.2f}"
    return False, f"overlap {overlap:.2f}"


def build_context(chunks: list[dict]) -> str:
    parts = []
    for n, c in enumerate(chunks, 1):
        pp = f" (printed page {c['printed_page']})" if c.get("printed_page") else ""
        parts.append(
            f"[S{n}] company={c['company']} | report={c['report_title']} ({c['fiscal_year']}) | "
            f"PDF page {c['pdf_page']}{pp} | section={c['section'] or '-'} | type={c['kind']}\n"
            f"{c['text']}\n"
        )
    return "\n".join(parts)


# ------------------------------------------------------------------------- answer
def answer_question(question: str, retriever: Retriever, top_k: int = CONTEXT_TOP,
                    do_rerank: bool = True) -> dict:
    chunks, diag = retriever.search(question, top_k=top_k, do_rerank=do_rerank)
    out: dict = {
        "question": question,
        "not_found": True,
        "answer": NOT_FOUND_MSG,
        "citations": [],
        "per_company": [],
        "caveats": [],
        "retrieved": [
            {
                "source_id": f"S{i}",
                "company": c["company"],
                "report_title": c["report_title"],
                "pdf_page": c["pdf_page"],
                "printed_page": c.get("printed_page"),
                "section": c["section"],
                "kind": c["kind"],
                "citation": citation_of(c),
                "scores": c["scores"],
                "text": c["text"],
            }
            for i, c in enumerate(chunks, 1)
        ],
        "diagnostics": {**diag, "guard": None, "provider": None},
    }

    # G1 ------------------------------------------------------------------
    if not chunks or diag["max_rerank"] < ABSTAIN_RERANK_SCORE:
        out["diagnostics"]["guard"] = "G1-low-relevance"
        out["answer"] = (
            NOT_FOUND_MSG
            + f" (best passage relevance {diag['max_rerank']:.2f} < threshold {ABSTAIN_RERANK_SCORE})"
        )
        return out

    user = f"SOURCES\n-------\n{build_context(chunks)}\n\nQUESTION\n--------\n{question}"
    try:
        raw, provider = llm.chat(SYSTEM, user, max_tokens=3000, temperature=0.0)
        parsed = llm.extract_json(raw)
    except Exception as e:  # noqa: BLE001
        out["diagnostics"]["guard"] = "LLM-error"
        out["answer"] = f"Could not produce a grounded answer (LLM/parse failure: {type(e).__name__}: {e})."
        return out
    out["diagnostics"]["provider"] = provider

    if parsed.get("not_found") is True:
        out["diagnostics"]["guard"] = "model-abstained"
        return out

    # G2 ------------------------------------------------------------------
    by_id = {f"S{i}": c for i, c in enumerate(chunks, 1)}
    verified, rejected = [], []
    for cit in parsed.get("citations") or []:
        sid = str(cit.get("source_id", "")).strip().upper()
        quote = str(cit.get("quote", ""))
        chunk = by_id.get(sid)
        if chunk is None:
            rejected.append({**cit, "reason": f"unknown source id {sid!r}"})
            continue
        ok, why = verify_quote(quote, chunk["text"])
        if ok:
            verified.append(
                {
                    "source_id": sid,
                    "company": chunk["company"],
                    "report_title": chunk["report_title"],
                    "pdf_page": chunk["pdf_page"],
                    "printed_page": chunk.get("printed_page"),
                    "citation": citation_of(chunk),
                    "quote": quote,
                    "supports": cit.get("supports", ""),
                    "match": why,
                }
            )
        else:
            rejected.append({**cit, "reason": why})

    out["rejected_citations"] = rejected

    # G3 ------------------------------------------------------------------
    if not verified:
        out["diagnostics"]["guard"] = "G3-no-verified-citation"
        out["answer"] = NOT_FOUND_MSG + " (the model's claims could not be traced to a cited page)."
        return out

    valid_ids = {v["source_id"] for v in verified}
    per_company = [
        pc for pc in (parsed.get("per_company") or [])
        if str(pc.get("source_id", "")).upper() in valid_ids
    ]

    out.update(
        {
            "not_found": False,
            "answer": str(parsed.get("answer", "")).strip(),
            "citations": verified,
            "per_company": per_company,
            "caveats": [str(c) for c in (parsed.get("caveats") or [])],
        }
    )
    out["diagnostics"]["guard"] = "passed"
    return out


def render(res: dict) -> str:
    lines = [f"Q: {res['question']}", ""]
    lines.append(res["answer"] if res["not_found"] else res["answer"])
    if res.get("per_company"):
        lines.append("")
        for pc in res["per_company"]:
            lines.append(f"  - {pc.get('company')}: {pc.get('value')}  [{pc.get('source_id')}]")
    if res["citations"]:
        lines += ["", "Citations:"]
        for c in res["citations"]:
            lines.append(f"  {c['source_id']} {c['citation']}  ({c['match']})")
            lines.append(f"       \"{c['quote'][:200]}\"")
    if res.get("caveats"):
        lines += ["", "Caveats:"] + [f"  ! {c}" for c in res["caveats"]]
    d = res["diagnostics"]
    lines += ["", f"[guard={d['guard']} provider={d['provider']} max_rerank={d.get('max_rerank'):.2f} "
                  f"targets={d.get('targets')}]"]
    return "\n".join(lines)


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What was Infosys revenue in FY2026?"
    r = Retriever()
    print(render(answer_question(q, r)))
