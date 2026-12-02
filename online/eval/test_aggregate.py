"""Guardrails for the cross-company ranking path (A0).

No LLM and no retrieval: these check the routing and the arithmetic, both of
which are deterministic. The reason this path exists is a measured failure -
asked for the highest attrition, the retrieval path covered 3 of 5 companies
and picked one report's actuarial assumption range (15.00%-25.09%) over its
13.3% attrition rate - so the tests assert the properties that failure violated.

Run:  python online/eval/test_aggregate.py
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from offline.settings import COMPANIES
from online.aggregate import aggregate_answer, direction, match_metric, wants_ranking

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def main() -> int:
    print("routing")
    for q, metric in [
        ("Which company has the highest attrition rate?", "attrition_pct"),
        ("Which company has the highest employee turnover?", "attrition_pct"),
        ("Which company employs the most people?", "headcount"),
        ("Which company has the largest workforce?", "headcount"),
        ("Which company has the lowest operating margin?", "op_margin_pct"),
        ("Which company earned the most revenue?", "revenue_inr"),
        ("Which company has the highest dollar revenue?", "revenue_usd"),
    ]:
        check(f"routes to {metric}", match_metric(q) == metric, f"got {match_metric(q)}")

    # "turnover" is revenue in Indian reporting; "turnover rate" is attrition
    check("'turnover' routes to revenue", match_metric("Which company has the highest turnover?") == "revenue_inr")
    check("'turnover rate' routes to attrition",
          match_metric("Which company has the highest turnover rate?") == "attrition_pct")

    print("\ndirection and gating")
    check("highest detected", direction("which is the highest?") == "highest")
    check("lowest detected", direction("which is the lowest?") == "lowest")
    check("a plain single-company question is not a ranking",
          not wants_ranking("What was the attrition rate in FY2026?"))
    check("a ranking question is detected", wants_ranking("Which company has the most employees?"))
    check("an unmappable ranking question falls through to retrieval",
          aggregate_answer("Which company has the best office culture?") is None)

    # Regression: matching keywords anywhere in the question routed
    # "which company's employees are most happy with their manager?" to
    # HEADCOUNT, because it contains the word "employees". It then answered a
    # different question confidently, which is worse than not answering. The
    # subject of the comparison is what must match, not any word in it.
    for q in ("which company's employees are most happy with their manager?",
              "Which company has the most engaged employees?",
              "Which company's employees trust their manager the most?",
              "Which company has the best diversity among its employees?",
              "Which company has the most satisfied workforce?"):
        check("a non-metric subject does not hijack a metric",
              match_metric(q) is None and aggregate_answer(q) is None, q[:48])

    print("\nscoping and unit display")
    # A question that names companies must answer about THOSE companies.
    named = aggregate_answer("Compare the revenue of Infosys and Wipro",
                             companies=["Infosys", "Wipro"])
    check("a question naming companies ranks only those",
          named is not None and len(named["per_company"]) == 2,
          f"{len(named['per_company']) if named else 'None'} companies")

    # The ranking must be legible in ONE unit. Showing only the printed figure
    # listed "Wipro 926,240 INR million" beside "HCLTech 1,30,144 INR crore",
    # which reads as though Wipro is larger - 926,240 million IS 92,624 crore.
    rev = aggregate_answer("Which company has the highest revenue?")
    vals = [pc["value"] for pc in rev["per_company"]]
    check("every ranked value is stated in the chart's unit",
          all("INR crore" in v for v in vals), str(vals[:2]))
    check("a converted figure keeps its printed form for traceability",
          any("printed" in v for v in vals))
    pct = aggregate_answer("Which company has the highest attrition rate?")
    check("a percentage is not cluttered with a redundant printed form",
          not any("printed" in pc["value"] for pc in pct["per_company"]),
          str([pc["value"] for pc in pct["per_company"]][:2]))

    print("\nanswer properties")
    for q in ("Which company has the highest attrition rate?",
              "Which company employs the most people?",
              "Which company has the lowest operating margin?"):
        res = aggregate_answer(q)
        if res is None:
            check(f"{q[:38]}: answered", False, "returned None")
            continue
        cits = res["citations"]
        vals = [c for c in res["per_company"]]
        check(f"{q[:38]}: covers every company", len(vals) == len(COMPANIES),
              f"{len(vals)}/{len(COMPANIES)}")
        check(f"{q[:38]}: every value cited to a page",
              all(isinstance(c["pdf_page"], int) and c["quote"] for c in cits))
        check(f"{q[:38]}: nothing was generated",
              res["diagnostics"]["provider"].startswith("none"))
        # the ordering must actually be sorted the way it claims
        import pandas as pd
        from offline.settings import METRICS_CSV
        df = pd.read_csv(METRICS_CSV)
        df = df[(df.metric == res["diagnostics"]["metric"]) & (df.verified == True)]  # noqa: E712
        order = [c["company"] for c in cits]
        series = {r["company"]: float(r["value"]) for _, r in df.iterrows()}
        got = [series[c] for c in order]
        want = sorted(got, reverse=(res["diagnostics"]["direction"] != "lowest"))
        check(f"{q[:38]}: ranking is correctly ordered", got == want, f"{got}")
        # a measure scoped differently per company must say so
        if res["diagnostics"]["metric"] in ("attrition_pct", "headcount"):
            check(f"{q[:38]}: comparability caveat present",
                  any("scope this measure differently" in c for c in res["caveats"]))

    print()
    if FAILURES:
        print(f"{len(FAILURES)} ranking check(s) FAILED: {', '.join(FAILURES[:6])}")
        return 1
    print("all ranking guardrails passed")
    return 0


def test_all_checks_pass() -> None:
    """pytest entry point.

    Without this, pytest either collected nothing from this file or collected
    helpers that record failures in a list and therefore always "passed" - a
    deliberately broken guard produced "2 passed" while the direct run exited 1.
    A harness that can report green while the guardrails fail is worse than no
    harness, so the suite is asserted as a whole.
    """
    assert main() == 0, "see the printed report above for the failing checks"


if __name__ == "__main__":
    raise SystemExit(main())
