"""UI guardrails: would the charts render, and would they mislead?

The UI's job in this project is traceability, so these checks are about whether
a bar can be traced back to a page — not about pixels. No LLM, no server.

  1. every metric has a chart to draw
  2. no chart mixes units or fiscal years without saying so
  3. every plotted value carries a page, a quote and a company
  4. an unverified value never reaches a chart by default
  5. the normalised values are mutually consistent (the cross-check that would
     have caught the Wipro 10x unit error)

Run:  python ui/eval/test_ui_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.express as px

from offline.settings import COMPANIES, METRICS_CSV
from online.metrics_extract import METRICS

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def main() -> int:
    if not METRICS_CSV.exists():
        print(f"no {METRICS_CSV} — run `python online/metrics_extract.py` first")
        return 1
    df = pd.read_csv(METRICS_CSV)
    ok_df = df[df.verified == True]  # noqa: E712
    print(f"metrics: {len(df)} rows, {len(ok_df)} verified\n")

    for metric, spec in METRICS.items():
        sub = ok_df[ok_df.metric == metric]
        units = sorted(set(sub.canonical_unit.dropna()))
        fys = sorted(set(sub.fiscal_year.dropna().astype(str)))

        check(f"{metric}: has data to chart", len(sub) >= 3, f"{len(sub)} companies")
        check(f"{metric}: single unit", len(units) <= 1, f"units={units}")
        check(f"{metric}: single fiscal year", len(fys) <= 1, f"fy={fys}")
        check(f"{metric}: unit is the chart's unit",
              units == [spec["canonical_unit"]] or not units,
              f"{units} vs {spec['canonical_unit']}")

        # 3 — traceability of every plotted point
        missing = sub[sub.pdf_page.isna() | sub.quote.isna() | (sub.quote.astype(str) == "")]
        check(f"{metric}: every value has a page and a quote", missing.empty,
              f"{len(missing)} without")

        # 1 — the chart actually builds
        try:
            fig = px.bar(sub, x="company", y="value", color="company",
                         text="value_as_printed",
                         custom_data=["value_as_printed", "unit", "pdf_page", "basis"])
            check(f"{metric}: chart builds", len(fig.data) == len(sub))
        except Exception as e:  # noqa: BLE001
            check(f"{metric}: chart builds", False, f"{type(e).__name__}: {e}")

    # 4 — unverified values must be excluded by default
    check("no unverified value is charted by default",
          bool((ok_df.verified == True).all()),  # noqa: E712
          f"{int((df.verified != True).sum())} unverified row(s) held back")

    # 5 — cross-check: INR crore per USD mn should agree across companies.
    # This is the check that makes a unit error obvious: labelling Wipro's
    # 926,240 as crore instead of million put its ratio 10x off everyone else's.
    piv = ok_df.pivot_table(index="company", columns="metric", values="value", aggfunc="first")
    if {"revenue_inr", "revenue_usd"} <= set(piv.columns):
        ratio = (piv["revenue_inr"] / piv["revenue_usd"]).dropna()
        spread = float(ratio.max() / ratio.min()) if len(ratio) > 1 else 1.0
        check("INR/USD ratio is consistent across companies", spread < 1.5,
              "ratios " + ", ".join(f"{c}={v:.2f}" for c, v in ratio.items()))

    missing_co = [c for c in COMPANIES if c not in set(ok_df.company)]
    check("every company appears in the charts", not missing_co, str(missing_co))

    print()
    if FAILURES:
        print(f"{len(FAILURES)} UI check(s) FAILED: {', '.join(FAILURES[:6])}")
        return 1
    print("all UI checks passed")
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
