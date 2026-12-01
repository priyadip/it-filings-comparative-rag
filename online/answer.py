"""Stage 5 - grounded answering with verified citations and honest refusal.

Four independent guards stand between the retriever and the user:

  G0  Out-of-scope company.  If the question asks about a company whose report
      is not in the corpus (TCS, Accenture, ...), refuse by name. This guard
      exists because calibration proved a relevance threshold CANNOT catch it:
      "What was TCS's revenue in FY2026?" scores +4.08 on the reranker, higher
      than 8 of the 15 answerable gold questions, since its wording matches
      our revenue pages almost exactly.

  G1  Pre-LLM abstention.  If the best cross-encoder score for the question is
      below ABSTAIN_RERANK_SCORE, nothing in the corpus is plausibly relevant
      and we refuse before spending a token. Deliberately permissive: the
      answerable/unanswerable score distributions overlap, so this guard only
      catches the clear cases and G2/G3 do the real work.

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

if __package__ in (None, ""):          # allow `python online/answer.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from offline.retriever import Retriever, citation_of, detect_companies
from offline.settings import (COMPANIES, CONTEXT_CHAR_BUDGET,
                              CONTEXT_CHUNK_CHARS, CONTEXT_TOP, INR_UNIT)
from online import client
from online.extractive import extractive_answer
from online.guards import (CORPUS_WIDE, OUT_OF_SCOPE, out_of_scope_intent,
                           scope_decision, verify_quote)
from online.schemas import GroundedAnswer
from online.settings import ABSTAIN_RERANK_SCORE

def unit_convention_lines() -> str:
    """Describe each report's printed unit, straight from the source register.

    Generated, never hard-coded: adding a company to config/sources.yaml must be
    enough, and a stale hand-written sentence here would actively mislead the
    model about units - the one thing that already caused a 10x error.
    """
    by_unit: dict[str, list[str]] = {}
    for company, unit in INR_UNIT.items():
        by_unit.setdefault(unit, []).append(company)
    if len(by_unit) <= 1:
        only = next(iter(by_unit), "")
        return f"   All reports in scope print {only}.\n" if only else ""
    parts = [f"   - {', '.join(sorted(cos))} print {unit}"
             for unit, cos in sorted(by_unit.items())]
    return ("   The reports do NOT all use the same unit (1 crore = 10 million):\n"
            + "\n".join(parts) + "\n")


SUPERLATIVE_RE = re.compile(
    r"\b(highest|lowest|best|worst|most|least|largest|smallest|top|bottom|"
    r"greater than|more than|less than|outperform\w*|leads|leading)\b", re.I)

NOT_FOUND_MSG = (
    "Not found in the reports. The retrieved pages of the annual reports in scope do not "
    "contain evidence that answers this question."
)

SYSTEM_TEMPLATE = """You answer questions about Indian IT companies using ONLY the numbered SOURCES provided.

Hard rules:
1. Use nothing but the SOURCES. No outside knowledge, no memory of these companies, no estimates.
2. Every factual claim must be supported by a verbatim quote copied character-for-character
   from a SOURCE. Copy the digits exactly; a quote whose numbers differ from the source is
   rejected automatically.
3. If the SOURCES do not contain the answer, set not_found = true. Partial evidence is not an
   answer, and a related number is not the number asked for.
4. Never compute a figure that is not printed in the SOURCES, except a difference or ratio
   between figures you quote; if you do that, say it is derived and quote both inputs.
5. If figures are not like-for-like, say so in `caveats` instead of comparing them silently.
{unit_conventions}   Attrition is also scoped differently per company (voluntary vs LTM,
   IT services only vs group-wide).
6. Reading tables: a "Note"/"Note No." column holds cross-references (2.18, 26, 44), not
   values. Financial statements show the current and prior year side by side - use the year
   ended March 31, 2026 unless asked otherwise. Units live in the caption above the table.
7. Attach [S1]-style markers to each claim in `answer`.
8. Use `per_company` only for questions that compare companies.
9. SUPERLATIVES. Do not say "highest", "lowest", "best", "most" or "least" unless you have
   quoted a figure for EVERY company being compared and listed each in `per_company`. If you
   can only evidence some of them, give the figures you have, name which companies you could
   not evidence, and say the ranking is therefore incomplete. A superlative drawn from one
   citation is a guess, not an answer."""


SYSTEM = SYSTEM_TEMPLATE.format(unit_conventions=unit_convention_lines())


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
def answer_question(question: str, retriever: Retriever, top_k: int = CONTEXT_TOP,
                    do_rerank: bool = True, allow_extractive: bool = True) -> dict:
    # G0 runs FIRST, because its outcome decides how to retrieve. An
    # out-of-scope question should not cost a retrieval at all, and a
    # corpus-wide one ("which company reports the highest attrition?") must fan
    # out across every company rather than search one undifferentiated pool -
    # measured: as a single branch it scored -2.96 and was wrongly refused by
    # G1, because no single passage answers a question about all five reports.
    why_intent = out_of_scope_intent(question)
    decision, named = scope_decision(question)

    if why_intent or decision == OUT_OF_SCOPE:
        guard = "G0b-out-of-scope-intent" if why_intent else "G0-out-of-scope"
        message = ("Not found in the reports. " + why_intent) if why_intent else (
            "Not found in the reports. This question does not refer to any of the annual "
            "reports in this corpus, which cover: " + ", ".join(COMPANIES) + ". If you meant "
            "one of them, name it; for a question about all of them, phrase it as a "
            "comparison (for example \"which company reports the highest attrition?\")."
        )
        return {
            "question": question, "not_found": True, "extractive": False,
            "answer": message, "citations": [], "per_company": [], "caveats": [],
            "retrieved": [],
            "diagnostics": {"guard": guard, "provider": None, "scope": decision,
                            "targets": named, "max_rerank": float("-inf"), "n_cands": 0},
        }

    companies = COMPANIES if decision == CORPUS_WIDE else None
    chunks, diag = retriever.search(question, top_k=top_k, companies=companies,
                                    do_rerank=do_rerank)
    out: dict = {
        "question": question,
        "not_found": True,
        "extractive": False,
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

    out["diagnostics"]["scope"] = decision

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
        parsed, provider = client.structured(SYSTEM, user, GroundedAnswer)
    except Exception as e:  # noqa: BLE001
        # No provider reachable (both daily token quotas were exhausted during
        # this build). Rather than lose R2 entirely, fall back to quoting the
        # reports verbatim - allowed explicitly by the brief - and label it.
        if allow_extractive:
            ex = extractive_answer(question, chunks)
            if ex["spans"]:
                out.update({
                    "not_found": False,
                    "extractive": True,
                    "answer": ex["answer"],
                    "citations": [
                        {
                            "source_id": sp["source_id"], "company": sp["company"],
                            "report_title": sp["report_title"], "pdf_page": sp["pdf_page"],
                            "printed_page": sp["printed_page"],
                            "citation": citation_of(chunks[int(sp["source_id"][1:]) - 1]),
                            "quote": sp["quote"], "supports": "verbatim extract",
                            "match": "verbatim",
                        }
                        for sp in ex["spans"]
                    ],
                })
                out["diagnostics"]["guard"] = "extractive-fallback"
                out["diagnostics"]["llm_error"] = f"{type(e).__name__}: {str(e)[:160]}"
                return out
        out["diagnostics"]["guard"] = "LLM-error"
        out["answer"] = f"Could not produce a grounded answer ({type(e).__name__}: {str(e)[:200]})."
        return out
    out["diagnostics"]["provider"] = provider

    if parsed.not_found:
        out["diagnostics"]["guard"] = "model-abstained"
        return out

    # G2 ------------------------------------------------------------------
    by_id = {f"S{i}": c for i, c in enumerate(chunks, 1)}
    verified, rejected = [], []
    for cit in parsed.citations:
        sid, quote = cit.source_id, cit.quote
        chunk = by_id.get(sid)
        if chunk is None:
            rejected.append({"source_id": sid, "quote": quote,
                             "reason": f"source id {sid!r} was not in the prompt"})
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
                    "supports": cit.supports,
                    "match": why,
                }
            )
        else:
            rejected.append({"source_id": sid, "quote": quote, "reason": why})

    out["rejected_citations"] = rejected

    # G3 ------------------------------------------------------------------
    if not verified:
        out["diagnostics"]["guard"] = "G3-no-verified-citation"
        out["answer"] = NOT_FOUND_MSG + " (the model's claims could not be traced to a cited page)."
        return out

    valid_ids = {v["source_id"] for v in verified}
    per_company = [
        {"company": pc.company, "value": pc.value, "source_id": pc.source_id}
        for pc in parsed.per_company
        if pc.source_id in valid_ids
    ]

    out.update(
        {
            "not_found": False,
            "answer": parsed.answer.strip(),
            "citations": verified,
            "per_company": per_company,
            "caveats": (out.get("caveats") or []) + list(parsed.caveats),
        }
    )
    # A superlative is only honest if every compared company was evidenced.
    # Measured failure: "which company reports the highest attrition rate?"
    # answered "HCLTech, at 12.5%" from a single citation, when Wipro discloses
    # 13.8% and LTIMindtree 13.3%. The model is instructed not to do this; this
    # check enforces it regardless of whether it complies.
    compared = COMPANIES if out["diagnostics"].get("scope") == CORPUS_WIDE else (
        out["diagnostics"].get("targets") or [])
    if len(compared) > 1 and SUPERLATIVE_RE.search(out["answer"]):
        evidenced = {pc["company"] for pc in out["per_company"]}
        evidenced |= {c["company"] for c in out["citations"]}
        missing = [c for c in compared if c not in evidenced]
        if missing:
            out["caveats"].append(
                "Ranking is incomplete: no figure was retrieved for "
                + ", ".join(missing)
                + ", so the comparison covers only "
                + ", ".join(c for c in compared if c in evidenced)
                + ". Treat any 'highest' or 'lowest' claim as provisional."
            )
            out["diagnostics"]["incomplete_ranking"] = missing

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
    q = " ".join(sys.argv[1:]) or (
        f"What was {COMPANIES[0]}'s revenue from operations in the latest fiscal year?")
    r = Retriever()
    print(render(answer_question(q, r)))
