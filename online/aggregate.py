"""Cross-company ranking questions, answered from the verified metric table.

"Which company has the highest attrition?" / "Who employs the most people?" is
a different problem from "What was <company>'s revenue?", and free-text
retrieval is the wrong mechanism for it: it must surface the *same concept* for
*every* company at once, and nothing makes it do that. Measured on the attrition
question, it found a figure for 3 of 5 companies and picked one report's
actuarial assumption range (15.00%-25.09%) over its 13.3% attrition rate -
because both are percentages on pages about employees.

The fix is not a better prompt. It is to answer from `data/metrics.csv`, where
every value has already passed five verification checks (quote verifies, digits
on the cited page, unit recognised, magnitude plausible, unit agrees with the
report's own convention), is normalised to one unit, and carries its page and
quote. The ranking is then computed in Python - the LLM is not asked to compare
numbers at all, which is exactly the step it is least reliable at and the step
that is easiest to verify without it.

What this path guarantees that the RAG path cannot:
  * the same metric for every company, or an explicit statement of who is missing;
  * one unit across the comparison, so the ordering is meaningful;
  * arithmetic that is not generated;
  * a page and a verbatim quote behind every number.

If a question does not map to a known metric, this returns None and the normal
retrieval path handles it.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from offline.settings import COMPANIES, METRICS_CSV
from online.metrics_extract import METRICS

# "highest" / "lowest" / neither (a plain comparison)
_HIGH = re.compile(r"\b(highest|most|largest|greatest|maximum|max|biggest|top|leads|leading)\b", re.I)
_LOW = re.compile(r"\b(lowest|least|smallest|minimum|min|fewest|bottom)\b", re.I)
# a question that wants a cross-company ordering rather than one company's value
_RANKING = re.compile(
    r"\b(which|whichever|rank|ranking|order|compare|comparison|versus|vs)\b", re.I)


def wants_ranking(question: str) -> bool:
    return bool(_RANKING.search(question) or _HIGH.search(question) or _LOW.search(question))


def direction(question: str) -> str:
    if _LOW.search(question):
        return "lowest"
    if _HIGH.search(question):
        return "highest"
    return "compare"


# Where the comparison's SUBJECT starts: everything after the ranking cue.
_CUE = re.compile(
    r"\b(highest|lowest|most|least|largest|smallest|greatest|maximum|minimum|"
    r"max|min|biggest|fewest|top|bottom|best|worst|rank(?:ed|ing)?|compare|"
    r"comparison)\b", re.I)
# Subjects that are plainly NOT one of the tabled metrics. Present so that a
# question whose subject we do not measure falls through to retrieval instead of
# being answered with a different metric that happens to share a word.
_SUBJECT_STOP = re.compile(
    r"\b(happy|happiest|satisf\w*|engag\w*|trust|moral\w*|culture|sentiment|"
    r"wellbeing|well-being|diverse|diversity|inclusive|training|learning|"
    r"reputation|brand|innovat\w*|sustainab\w*|carbon|emission|governance|"
    r"litigation|risk|award|recognition|client|customer)\b", re.I)


def _subject(question: str) -> str:
    """The span a ranking question is actually asking about.

    Matching metric keywords anywhere in the question is far too loose: "which
    company's employees are most happy with their manager?" contains the word
    "employees" and was therefore answered with a HEADCOUNT ranking - a
    confident answer to a different question, which is worse than no answer.
    The subject is what follows the ranking cue, so "most happy with their
    manager" yields "happy with their manager" and matches no metric.
    """
    m = _CUE.search(question)
    if not m:
        return question
    tail = question[m.end():]
    words = re.findall(r"[\w'&-]+", tail)
    return " ".join(words[:8])


def match_metric(question: str) -> str | None:
    """Route a ranking question to a metric, or None to fall through.

    Deliberately conservative: it must be clear that the question is about a
    metric we hold verified figures for. Anything else belongs to retrieval,
    which can at least say "not found" honestly.
    """
    subject = _subject(question)
    if _SUBJECT_STOP.search(subject):
        return None
    hay = " " + subject.lower() + " "
    best, best_score = None, 0.0
    for key, spec in METRICS.items():
        score = 0.0
        for kw in spec.get("keywords") or []:
            if re.search(rf"(?<![a-z]){re.escape(kw.lower())}(?![a-z])", hay):
                score = max(score, len(kw))      # longest matching keyword wins
        if score > best_score:
            best, best_score = key, score
    if best is None:
        return None
    # A currency qualifier anywhere in the question decides INR vs USD revenue.
    if best == "revenue_inr" and re.search(
            r"\b(usd|dollar|dollars|us\$|\$)\b", question, re.I):
        return "revenue_usd"
    return best


def _rows(metric: str) -> list[dict]:
    import pandas as pd

    if not METRICS_CSV.exists():
        return []
    df = pd.read_csv(METRICS_CSV)
    df = df[(df.metric == metric) & (df.verified == True)]  # noqa: E712
    return df.to_dict("records")


def aggregate_answer(question: str, metric: str | None = None,
                     companies: list[str] | None = None) -> dict | None:
    """Answer a cross-company ranking question, or None if this path cannot.

    Returns the same shape as `answer_question` so callers need no special case.
    """
    metric = metric or match_metric(question)
    if not metric or metric not in METRICS:
        return None
    rows = _rows(metric)
    # A question that names companies must be answered about THOSE companies.
    # Without this, "compare Infosys, Wipro and HCLTech" returned all five -
    # answering more than was asked, which is its own kind of wrong answer.
    if companies:
        wanted = {c.lower() for c in companies}
        rows = [r for r in rows if str(r["company"]).lower() in wanted]
    if len(rows) < 2:
        return None

    spec = METRICS[metric]
    unit = spec["canonical_unit"]
    units_seen = sorted({str(r["canonical_unit"]) for r in rows})
    if len(units_seen) > 1:
        # never rank across mixed units; fall back rather than mislead
        return None

    how = direction(question)
    ordered = sorted(rows, key=lambda r: float(r["value"]), reverse=(how != "lowest"))

    def _num(v: float) -> str:
        return f"{v:,.2f}".rstrip("0").rstrip(".") if v % 1 else f"{int(v):,}"

    def fmt(r: dict) -> str:
        """The comparable figure first, the figure as printed beside it.

        Showing only the printed value made the ranking unreadable: "Wipro
        926,240 INR million" listed beside "HCLTech 1,30,144 INR crore" reads as
        though Wipro is the larger company, when 926,240 million IS 92,624
        crore and the ordering underneath was correct. The comparison is stated
        in one unit; the printed figure stays for traceability.
        """
        printed = str(r["value_as_printed"]).strip()
        pu = str(r["unit"]).strip()
        printed_full = printed if (not pu or pu in printed) else (
            f"{printed}{pu}" if pu == "%" else f"{printed} {pu}")
        canon = f"{_num(float(r['value']))}{unit}" if unit == "%" else \
            f"{_num(float(r['value']))} {unit}"
        # Only show the printed form when it actually differs in substance.
        # "1,78,650 INR crore" vs "178,650 INR crore" is the same number in
        # Indian vs Western digit grouping, and repeating it is just noise.
        same_unit = pu and (pu.lower() in unit.lower() or unit.lower() in pu.lower())
        try:
            same_value = abs(float(re.sub(r"[^\d.]", "", printed) or "nan")
                             - float(r["value"])) < 0.005
        except ValueError:
            same_value = False
        if same_unit and same_value:
            return canon
        return f"{canon} (printed {printed_full})"

    citations, per_company = [], []
    for i, r in enumerate(ordered, 1):
        pp = f", printed p.{int(r['printed_page'])}" if r.get("printed_page") == r.get("printed_page") and str(r.get("printed_page")) not in ("nan", "None", "") else ""
        citations.append({
            "source_id": f"M{i}",
            "company": r["company"],
            "report_title": r["report_title"],
            "pdf_page": int(r["pdf_page"]),
            "printed_page": r.get("printed_page"),
            "citation": f"[{r['company']} | {r['report_title']} | PDF p.{int(r['pdf_page'])}{pp}]",
            "quote": str(r["quote"]),
            "supports": f"{spec['label']} = {fmt(r)}",
            "match": "verified metric (V1-V5)",
        })
        per_company.append({"company": r["company"], "value": fmt(r), "source_id": f"M{i}"})

    lead = ordered[0]
    label = spec["label"].lower()
    if how == "compare":
        answer = (f"{spec['label']} ({unit}), {lead['fiscal_year']}, ranked: "
                  + "; ".join(f"{r['company']} {fmt(r)}" for r in ordered) + ".")
    else:
        answer = (f"{lead['company']} has the {how} {label} of the reports in scope, at "
                  f"{fmt(lead)} ({lead['fiscal_year']}) [M1]. Full ranking: "
                  + "; ".join(f"{r['company']} {fmt(r)}" for r in ordered) + ".")

    caveats: list[str] = []
    asked = companies or COMPANIES
    missing = [c for c in asked if c not in {r["company"] for r in rows}]
    if missing:
        caveats.append(
            "No verified figure for " + ", ".join(missing)
            + f", so the ranking covers only {len(rows)} of {len(asked)} reports.")
    bases = {str(r["company"]): str(r.get("basis") or "") for r in rows}
    distinct = {b.lower() for b in bases.values() if b}
    if len(distinct) > 1:
        caveats.append(
            "The companies scope this measure differently, so the ordering is indicative "
            "rather than strictly like-for-like: "
            + "; ".join(f"{c} ({b})" for c, b in bases.items() if b) + ".")

    return {
        "question": question,
        "not_found": False,
        "extractive": False,
        "answer": answer,
        "citations": citations,
        "per_company": per_company,
        "caveats": caveats,
        "retrieved": [],
        "diagnostics": {
            "guard": "A0-verified-metric-table",
            "provider": "none (computed, not generated)",
            "scope": "corpus_wide",
            "targets": [r["company"] for r in ordered],
            "metric": metric,
            "direction": how,
            "max_rerank": float("inf"),
            "n_cands": len(rows),
        },
    }


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Which company has the highest attrition rate?"
    res = aggregate_answer(q)
    if res is None:
        print(f"no metric matched {q!r}; the retrieval path would handle it")
    else:
        d = res["diagnostics"]
        print(f"Q: {q}\n[{d['guard']} metric={d['metric']} direction={d['direction']}]\n")
        print(res["answer"], "\n")
        for c in res["citations"]:
            print(f"  {c['source_id']} {c['citation']}")
            print(f"       \"{c['quote'][:90]}\"")
        for c in res["caveats"]:
            print(f"  ! {c}")
