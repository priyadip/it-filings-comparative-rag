"""Guardrails: the four checks that stand between retrieval and the user.

These run on every query, so they live in the runtime package; their test
suites live in `online/eval/test_guards.py`, and their thresholds and word
lists in `config/guardrails.yaml`.

  G0   scope - the question must name a report in the register, or be
       explicitly about the whole corpus. Anything else is out of scope. No
       list of outside companies exists anywhere; see the note below.
  G0b  out-of-scope **intent** - share-price prediction, news/broker
       commentary, investment advice, or a period the reports cannot cover.
  G1   low relevance - the best cross-encoder logit is below threshold.
  G2   quote verification - the quote must appear on the page it cites, and
       every number in it must appear there too.
  G3   fail closed - if no citation survives G2, the answer becomes "not found".

Why G0/G0b exist rather than just a threshold: calibration over the whole gold
set showed the answerable (+0.24..+7.93) and unanswerable (-0.47..+4.08)
cross-encoder score ranges *overlap*. "What was TCS's revenue in FY2026?"
scores **+4.08**, higher than 8 of the 15 answerable questions, because its
wording matches our revenue pages almost exactly. The best single threshold
gets 17/21. Scope is a property of the question, not of retrieval similarity.
"""
from __future__ import annotations

import re

from offline.retriever import detect_companies
from online.settings import (MIN_QUOTE_CHARS, TOKEN_OVERLAP_THRESHOLD,
                             YEAR_MAX, YEAR_MIN)

# ------------------------------------------------------------------ G0: scope
# Decided by INVERSION, which needs no list of companies and no vocabulary list.
# A question either names a report in the register, or is explicitly about the
# whole corpus, or it is out of scope. Nothing has to *recognise* an outside
# company: a name that is not in the register simply fails to match, so an
# unknown company is refused by construction - including one nobody anticipated.
#
# Three earlier designs were built and measured before this one (all in
# notes/FAILED_ATTEMPTS.md):
#   * a list of ~28 competitors - never complete, and it inverts the moment a
#     report is ADDED: adding TCS's report would leave "TCS" refused;
#   * a 273-word generic-vocabulary list used to tell an organisation from
#     report jargon - it worked, but it was the same brittleness in a new coat,
#     and shrinking it introduced false alarms ("and" inside "North America and
#     Europe" turns out to be load-bearing);
#   * a NER model - missed a real competitor ("Cognizant"), split "Infosys" into
#     subword fragments, and tagged "Ind AS" and "Board of Directors" as ORGs;
#   * corpus document frequency - anti-correlated: outside companies appear in
#     3-5 of the five reports as clients, partners and auditors ("Oracle" 5/5),
#     while an in-scope company appears in 1 ("HCLTech" 1/5).
# Question SHAPES that are legitimately about the corpus as a whole rather than
# a named company. These are regexes, so they live here rather than in YAML:
# they are code, and they are covered by online/eval/test_guards.py.
_CORPUS_WIDE_RE = [
    re.compile(p, re.I) for p in (
        # "which company ...", "which of the five reports ..."
        r"\b(which|whichever)\b(?:\s+\w+){0,3}?\s*"
        r"\b(company|companies|firm|firms|report|reports|one)\b",
        # "all of the companies", "each report", "any of the five firms"
        r"\b(all|each|every|any)\s+(of\s+the\s+)?(\w+\s+)?(companies|firms|reports)\b",
        # "across the companies", "among the reports"
        r"\b(across|among|between)\s+(the\s+)?(\w+\s+)?(companies|firms|reports)\b",
        # "the highest margin of the companies", "most employees of any firm"
        r"\b(highest|lowest|best|worst|most|least|largest|smallest|top)\b"
        r"(?:\s+\w+){0,6}?\s*\b(company|companies|firms|reports)\b",
        # "compare the five companies"
        r"\bcompare\s+(the\s+)?(\w+\s+)?(companies|firms|reports)\b",
        # "the reports in scope", "the companies compared"
        r"\b(companies|firms|reports)\s+(in\s+scope|compared|covered)\b",
    )
]

IN_SCOPE = "in_scope"
CORPUS_WIDE = "corpus_wide"
OUT_OF_SCOPE = "out_of_scope"


def is_corpus_wide(question: str) -> bool:
    """Is this question about the corpus as a whole rather than a named company?"""
    return any(rx.search(question) for rx in _CORPUS_WIDE_RE)


def scope_decision(question: str) -> tuple[str, list[str]]:
    """-> (IN_SCOPE | CORPUS_WIDE | OUT_OF_SCOPE, companies named)."""
    named = detect_companies(question)
    if named:
        return IN_SCOPE, named
    if is_corpus_wide(question):
        return CORPUS_WIDE, []
    return OUT_OF_SCOPE, []


# ------------------------------------------------------------------- G0b: intent
# The brief puts three things explicitly out of scope: share-price prediction,
# anything sourced from news/broker notes/websites beyond the report, and
# investment advice. This guard matters doubly for the extractive fallback,
# which has no judgement of its own: measured without it, the fallback answered
# 4 of 6 unanswerable questions by quoting loosely related passages.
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

YEAR_RE = re.compile(r"\b(?:fy\s*-?\s*)?((?:19|20)\d{2})\b", re.I)
FY_SHORT_RE = re.compile(r"\bfy\s*-?\s*(\d{2})\b", re.I)


def out_of_scope_intent(question: str) -> str:
    """A reason string if the question asks for something out of scope, else ''."""
    q = question.lower()
    for pattern, reason in INTENT_RULES:
        if re.search(pattern, q):
            return reason
    years = {int(y) for y in YEAR_RE.findall(question)}
    years |= {2000 + int(y) for y in FY_SHORT_RE.findall(question)}
    bad = sorted(y for y in years if y < YEAR_MIN or y > YEAR_MAX)
    if bad and not (years - set(bad)):
        return (f"This asks about {', '.join(str(y) for y in bad)}. The reports in scope "
                f"cover FY2026 (year ended 31 March 2026) and its FY2025 comparatives, "
                f"with some multi-year tables back to about FY{YEAR_MIN % 100}.")
    return ""


# ------------------------------------------------------- G2: quote verification
NUM_TOKEN_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _norm(s: str) -> str:
    # markdown artefacts the layout engine emits must not decide a verification
    s = re.sub(r"<br\s*/?>", " ", s.lower())
    s = re.sub(r"[*_`|~#]+", " ", s)
    s = re.sub(r"[‐-―−]", "-", s)
    s = s.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip()


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9.%]+", _norm(s))


def numbers_in(s: str) -> set[str]:
    """Numeric tokens with digit grouping removed: '1,78,650' -> '178650'."""
    return {re.sub(r"[,\s]", "", m) for m in NUM_TOKEN_RE.findall(s)}


def verify_quote(quote: str, chunk_text: str) -> tuple[bool, str]:
    """Exact (normalised) containment, else high token overlap.

    Token overlap alone is not safe for financial text: a long quote with only
    the figure swapped can still score above the threshold (20 tokens, one
    wrong -> 0.95). So EVERY number in the quote must also be present on the
    page, whatever the overlap says. That makes it safe to keep the wording
    threshold loose - at 0.85 it rejected LTIMindtree's correctly extracted
    13.3% attrition (overlap 0.80) purely because the model re-wrapped a line.
    """
    q, t = _norm(quote), _norm(chunk_text)
    if len(q) < MIN_QUOTE_CHARS:
        return False, "quote too short"

    missing = numbers_in(quote) - numbers_in(chunk_text)
    if missing:
        return False, f"number(s) not on page: {sorted(missing)[:3]}"

    if q in t:
        return True, "exact"
    qt = _tokens(quote)
    if not qt:
        return False, "empty quote"
    tt = set(_tokens(chunk_text))
    overlap = sum(1 for w in qt if w in tt) / len(qt)
    if overlap >= TOKEN_OVERLAP_THRESHOLD:
        return True, f"overlap {overlap:.2f}"
    return False, f"overlap {overlap:.2f}"
