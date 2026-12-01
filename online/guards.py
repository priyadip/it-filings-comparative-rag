"""Guardrails: the four checks that stand between retrieval and the user.

These run on every query, so they live in the runtime package; their test
suites live in `online/eval/test_guards.py`, and their thresholds and word
lists in `config/guardrails.yaml`.

  G0   out-of-scope **company** - the question is about a company whose report
       is not in the corpus. Refused by name.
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

from offline.settings import COMPANIES, COMPANY_ALIASES
from online.settings import (MIN_QUOTE_CHARS, NON_ENTITY_TERMS,
                             TOKEN_OVERLAP_THRESHOLD, YEAR_MAX, YEAR_MIN)

# ------------------------------------------------------------------ G0: company
# ALLOWLIST. The corpus defines scope: the companies in config/sources.yaml and
# their aliases are in; any other organisation named in a question is out.
#
# This replaced a hand-written list of competitors, which was wrong twice over:
# it could never be complete, so an unlisted peer slipped straight through; and
# it would have broken on the first report ADDED to the corpus - putting TCS's
# annual report in DOCs/ would have left "TCS" permanently refused. There is now
# no company name in this file, in any config, or anywhere in the code.
def known_company_tokens() -> set[str]:
    """Every alias of every in-scope company, lower-cased."""
    known: set[str] = set()
    for company, aliases in COMPANY_ALIASES.items():
        known.add(company.lower())
        known.update(a.lower() for a in aliases)
    for company in COMPANIES:
        known.update(company.lower().split())
    return known


# A capitalised run of words, or an ALL-CAPS acronym: the shape an organisation
# name takes in a question. Possessives are stripped by the caller.
ENTITY_SPAN_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z&.\-]*(?:\s+(?:of|and|&)?\s*[A-Z][A-Za-z&.\-]*)*)\b")


# longest first, so "north america" is removed before "america"
_MULTIWORD_TERMS = sorted((t for t in NON_ENTITY_TERMS if " " in t),
                          key=len, reverse=True)


def _strip_possessive(s: str) -> str:
    return re.sub(r"[’']s?$", "", s).strip(" .,:;?!")


def _is_known(span: str, known: set[str]) -> bool:
    low = _strip_possessive(span).lower()
    if low in known or low.replace(" ", "") in {k.replace(" ", "") for k in known}:
        return True
    # a span like "Tech Mahindra's FY26" may carry trailing noise; check its words
    words = [w for w in low.split() if w]
    return bool(words) and all(w in known or w in NON_ENTITY_TERMS for w in words)


def unknown_organisations(question: str) -> list[str]:
    """Organisation-looking names in the question that are NOT in the corpus.

    Conservative by construction: a span is only reported when every one of its
    words is unknown to both the source register and the generic report/finance
    vocabulary in config/guardrails.yaml. That keeps "Ind AS", "North America",
    "Board of Directors" and the like from being mistaken for companies.
    """
    known = known_company_tokens()
    out: list[str] = []
    for m in ENTITY_SPAN_RE.finditer(question):
        span = _strip_possessive(m.group(0))
        if not span or len(span) < 2:
            continue
        low = span.lower()
        if low in NON_ENTITY_TERMS or _is_known(span, known):
            continue
        # Remove multi-word generic phrases first ("north america", "ind as",
        # "board of directors"), otherwise a span that joins two of them looks
        # like an unknown name.
        stripped = low
        for phrase in _MULTIWORD_TERMS:
            stripped = stripped.replace(phrase, " ")
        words = [w for w in re.split(r"\s+", stripped) if w]
        if any(w in known for w in words):          # mentions one of ours
            continue
        if not words or all(w in NON_ENTITY_TERMS for w in words):
            continue
        core = [w for w in words if w not in NON_ENTITY_TERMS]
        if not core:
            continue
        candidate = " ".join(core)
        if candidate in known:
            continue
        # `core` is what made this span unknown; the full span is what the
        # refusal message should name back to the user.
        out.append(_strip_possessive(span))
    # de-duplicate, keep order
    seen, uniq = set(), []
    for x in out:
        if x.lower() not in seen:
            seen.add(x.lower())
            uniq.append(x)
    return uniq


def display_name(name: str) -> str:
    """Render a detected name as-is; acronyms are already upper-case."""
    return name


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
