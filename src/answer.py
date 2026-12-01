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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (ABSTAIN_RERANK_SCORE, COMPANIES, CONTEXT_CHAR_BUDGET,  # noqa: E402
                    CONTEXT_CHUNK_CHARS, CONTEXT_TOP, OUT_OF_SCOPE_COMPANIES)
import llm  # noqa: E402
from extractive import extractive_answer  # noqa: E402
from retriever import Retriever, citation_of, detect_companies  # noqa: E402
from schemas import GroundedAnswer  # noqa: E402

NOT_FOUND_MSG = (
    "Not found in the reports. The retrieved pages of the annual reports in scope do not "
    "contain evidence that answers this question."
)

SYSTEM = """You answer questions about Indian IT companies using ONLY the numbered SOURCES provided.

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
   The companies do NOT all use the same unit: HCLTech and Infosys print INR crore, while
   LTIMindtree, Tech Mahindra and Wipro print INR million (1 crore = 10 million). Attrition is
   also scoped differently per company (voluntary vs LTM, IT services only vs group-wide).
6. Reading tables: a "Note"/"Note No." column holds cross-references (2.18, 26, 44), not
   values. Financial statements show the current and prior year side by side - use the year
   ended March 31, 2026 unless asked otherwise. Units live in the caption above the table.
7. Attach [S1]-style markers to each claim in `answer`.
8. Use `per_company` only for questions that compare companies."""


# --------------------------------------------------------------------------- utils
def _norm(s: str) -> str:
    # markdown artefacts the layout engine emits (**bold**, ~~strike~~, | cells,
    # <br> inside table cells) must not decide whether a quote verifies
    s = re.sub(r"<br\s*/?>", " ", s.lower())
    s = re.sub(r"[*_`|~#]+", " ", s)
    s = re.sub(r"[‐-―−]", "-", s)
    s = s.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip()


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9.%]+", _norm(s))


NUM_TOKEN_RE = re.compile(r"\d[\d,]*\.?\d*")


def _numbers(s: str) -> set[str]:
    """Numeric tokens, digit-grouping removed: {'1,78,650', '2.18'} -> {'178650','2.18'}."""
    return {re.sub(r"[,\s]", "", m) for m in NUM_TOKEN_RE.findall(s)}


def verify_quote(quote: str, chunk_text: str) -> tuple[bool, str]:
    """Exact (normalised) containment, else high token overlap.

    The token-overlap fallback alone is not safe for financial text: a long
    quote in which only the figure has been swapped can still score above the
    threshold (20 tokens, one wrong -> 0.95). So EVERY number in the quote must
    also be present in the chunk, whatever the overlap says.
    """
    q, t = _norm(quote), _norm(chunk_text)
    # 6, not 8: a headline figure on an infographic page is sometimes printed
    # as little as "$14.7B", and there is no longer sentence to quote. Figure
    # integrity is enforced by the number check below regardless of length.
    if len(q) < 6:
        return False, "quote too short"

    missing = _numbers(quote) - _numbers(chunk_text)
    if missing:
        return False, f"number(s) not on page: {sorted(missing)[:3]}"

    if q in t:
        return True, "exact"
    qt = _tokens(quote)
    if not qt:
        return False, "empty quote"
    tt = set(_tokens(chunk_text))
    overlap = sum(1 for w in qt if w in tt) / len(qt)
    # 0.75, not 0.85: this check guards WORDING only. Figure integrity is
    # enforced separately and absolutely by the number check above, so a
    # slightly loose wording threshold cannot let a wrong number through. At
    # 0.85 it rejected LTIMindtree's correctly extracted 13.3% attrition
    # (overlap 0.80) purely because the model re-wrapped the sentence.
    if overlap >= 0.75:
        return True, f"overlap {overlap:.2f}"
    return False, f"overlap {overlap:.2f}"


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


# ---------------------------------------------------------------- G0b: intent
# The brief puts three things explicitly out of scope: share-price prediction,
# anything sourced from news/broker notes/websites beyond the report, and
# investment advice. Those are properties of the QUESTION, not of retrieval, so
# they are refused by intent rather than by score. This matters doubly for the
# extractive fallback, which has no judgement of its own: measured without this
# guard, it happily quoted passages in answer to "What will Infosys's share
# price be in December 2027?" and "Should I buy HCLTech stock?" - 4 of 6
# unanswerable questions were answered.
INTENT_RULES: list[tuple[str, str]] = [
    (r"\b(should\s+(i|we|one)|worth\s+(buying|investing)|good\s+(buy|investment)|"
     r"recommend(ation)?\b|buy\s+or\s+sell|invest\s+in\b|price\s+target)",
     "This asks for investment advice, which an annual report does not contain and "
     "which is out of scope."),
    (r"\b(will\s+be|will\s+the|going\s+to\s+be|predict|forecast|projected\s+price|"
     r"future\s+price|share\s+price\s+(in|be|for))",
     "This asks for a prediction. Annual reports disclose what has happened, not what "
     "will happen, and share-price prediction is out of scope."),
    (r"\b(analyst|analysts|brokerage|broker\s+note|broker\s+report|press|news|"
     r"media\s+report|rumou?r|social\s+media|twitter|reddit)",
     "This asks for commentary from outside the reports (news, broker or analyst "
     "material), which is out of scope."),
]

# Only FY2026 and its FY2025 comparatives are in scope, but several reports print
# four- or five-year histories, so the window is deliberately generous: refuse
# only years that no table in these reports could cover.
YEAR_MIN, YEAR_MAX = 2021, 2026
YEAR_RE = re.compile(r"\b(?:fy\s*-?\s*)?((?:19|20)\d{2})\b", re.I)
FY_SHORT_RE = re.compile(r"\bfy\s*-?\s*(\d{2})\b", re.I)


def out_of_scope_intent(question: str) -> str:
    """G0b - a reason string if the question asks for something out of scope."""
    q = question.lower()
    for pattern, reason in INTENT_RULES:
        if re.search(pattern, q):
            return reason
    years = {int(y) for y in YEAR_RE.findall(question)}
    years |= {2000 + int(y) for y in FY_SHORT_RE.findall(question)}
    bad = sorted(y for y in years if y < YEAR_MIN or y > YEAR_MAX)
    if bad and not (years - set(bad)):
        return (f"This asks about {', '.join(str(y) for y in bad)}. The reports in scope cover "
                f"FY2026 (year ended 31 March 2026) and its FY2025 comparatives, with some "
                f"multi-year tables back to about FY{YEAR_MIN % 100}.")
    return ""


ACRONYMS = {"tcs", "ibm", "dxc", "sap", "ltts", "kpit", "hcl", "bpm"}


def display_name(alias: str) -> str:
    """'tcs' -> 'TCS', 'tata consultancy' -> 'Tata Consultancy'."""
    return " ".join(w.upper() if w in ACRONYMS else w.capitalize() for w in alias.split())


def out_of_scope_companies(question: str) -> list[str]:
    """G0 - names in the question that belong to companies we do not hold."""
    q = " " + re.sub(r"[^a-z0-9&' ]+", " ", question.lower()) + " "
    hits = []
    for name in OUT_OF_SCOPE_COMPANIES:
        if re.search(rf"(?<![a-z]){re.escape(name)}(?![a-z])", q):
            hits.append(name)
    return hits


# ------------------------------------------------------------------------- answer
def answer_question(question: str, retriever: Retriever, top_k: int = CONTEXT_TOP,
                    do_rerank: bool = True, allow_extractive: bool = True) -> dict:
    chunks, diag = retriever.search(question, top_k=top_k, do_rerank=do_rerank)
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

    # G0b -----------------------------------------------------------------
    why_intent = out_of_scope_intent(question)
    if why_intent:
        out["diagnostics"]["guard"] = "G0b-out-of-scope-intent"
        out["answer"] = "Not found in the reports. " + why_intent
        return out

    # G0 ------------------------------------------------------------------
    foreign = out_of_scope_companies(question)
    in_scope = detect_companies(question)
    if foreign and not in_scope:
        out["diagnostics"]["guard"] = "G0-out-of-scope-company"
        out["answer"] = (
            "Not found in the reports. This question is about "
            + ", ".join(sorted({display_name(f) for f in foreign}))
            + ", whose annual report is not part of this corpus. The reports in scope are: "
            + ", ".join(COMPANIES) + "."
        )
        return out
    if foreign:
        out["caveats"] = [
            "The question also mentions "
            + ", ".join(sorted({display_name(f) for f in foreign}))
            + ", which is not in the corpus; only the in-scope companies are answered."
        ]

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
        parsed, provider = llm.structured(SYSTEM, user, GroundedAnswer, max_tokens=3500)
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
