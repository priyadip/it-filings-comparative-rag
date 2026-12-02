"""Regression tests for the offline building blocks.

Pure functions, no corpus, no API, milliseconds to run. Every case below is a
bug that actually occurred during the build, kept so it cannot come back:

  * unit declarations  - a P&L chunk with no unit let 926,240 INR million be
                         reported as INR crore, a 10x error
  * statement scope    - a chunk with no scope word let a standalone figure be
                         reported as consolidated, a 20% error
  * BM25 tokenizer     - digit grouping must normalise so a query typed
                         "423076" matches a printed "423,076"
  * fiscal year        - "2025-26" names the year it ENDS in; reading the first
                         number put four of five reports a year out

Run:  python offline/eval/test_units.py
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from offline.bm25 import tokenize
from offline.chunker import (BOTH_SCOPES, blocks_of_page, scope_declaration,
                             split_table, unit_declarations)
from offline.discover import _fiscal_year
from offline.settings import TABLE_MAX_CHARS

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def check_unit_declarations() -> None:
    print("unit declarations (the 10x bug)")
    cases = [
        ("(` in millions, except share and per share data, unless otherwise stated)", "million"),
        ("(All amounts in crores of ₹, except share data and as stated otherwise)", "crore"),
        ("(In ` crore, except equity share and per equity share data)", "crore"),
        ("( D in Million, unless otherwise stated)", "million"),
        ("(Amounts in lakhs)", "lakh"),
    ]
    for line, expect in cases:
        found = unit_declarations(line, line)
        ok = bool(found) and expect in found[0].lower()
        check(f"detects {expect!r}", ok, f"got {found}")
    check("no false unit on ordinary prose",
          not unit_declarations("We continue to invest in our people and our clients.", ""))


def check_statement_scope() -> None:
    print("\nstatement scope (the standalone/consolidated bug)")
    cases = [
        ("Notes to the Consolidated Financial Statements", "consolidated"),
        ("STANDALONE FINANCIAL STATEMENT UNDER IND AS", "standalone"),
        ("Standalone Statement of Profit and Loss", "standalone"),
        ("Consolidated Balance Sheet", "consolidated"),
    ]
    for text, expect in cases:
        check(f"header {expect!r}", scope_declaration(text, text) == expect,
              f"got {scope_declaration(text, text)!r}")

    # the fallback: in Indian reporting "the Company" is standalone, "the Group"
    # is consolidated. Only used when it is lopsided.
    company = " ".join(["The Company presents revenues net of indirect taxes."] * 4)
    group = " ".join(["The Group presents revenues net of indirect taxes."] * 4)
    check("'the Company' implies standalone", scope_declaration(company, company) == "standalone")
    check("'the Group' implies consolidated", scope_declaration(group, group) == "consolidated")
    # A page that shows BOTH columns must say so rather than pick one. Found by
    # this very test: the earlier version labelled a combined highlights table
    # with whichever word it matched first, which hides a column whose figures
    # differ by 2-3x (HCLTech prints 1,30,144 beside 55,031).
    check("a page naming both scopes in its heading says both",
          scope_declaration("Consolidated and Standalone Financial Statements", "") == BOTH_SCOPES)
    columns = "Particulars\nStandalone\nConsolidated\nRevenue from operations\n55,031\n1,30,144"
    check("side-by-side column headers say both",
          scope_declaration(columns, columns) == BOTH_SCOPES)
    narrative = ("Notes to the Consolidated Financial Statements. On a consolidated basis "
                 "revenue grew. The consolidated position improved. Consolidated cash rose.")
    check("narrative mentions do not fake a both-column page",
          scope_declaration(narrative, narrative) == "consolidated",
          scope_declaration(narrative, narrative))
    check("silent page yields no scope",
          scope_declaration("Revenue grew during the year.", "") == "")


def check_tokenizer() -> None:
    print("\nBM25 tokenizer (digit grouping)")
    check("comma grouping normalised", "423076" in tokenize("INR 423,076 Million"))
    check("Indian grouping normalised", "178650" in tokenize("revenue of 1,78,650 crore"))
    check("percent kept both ways",
          {"11.3", "11.3%"} <= set(tokenize("rose 11.3% to")), tokenize("rose 11.3% to"))
    check("decimals preserved", "4763.8" in tokenize("USD 4,763.8 Million"))
    check("stopwords dropped", "the" not in tokenize("the revenue of the company"))
    check("finance terms survive folding",
          {"attrition", "ebit"} <= set(tokenize("EBIT and attrition")), tokenize("EBIT and attrition"))


def check_fiscal_year() -> None:
    print("\nfiscal year (the off-by-one-year bug)")
    cases = [
        ("for the year ended March 31, 2026", "FY2026"),
        ("Integrated Annual Report 2025-26", "FY2026"),
        ("Annual Report 2024–25", "FY2025"),
        ("FY2026 highlights", "FY2026"),
        ("no year here at all", ""),
    ]
    for text, expect in cases:
        got = _fiscal_year(text)
        check(f"{text[:34]!r} -> {expect or 'none'}", got == expect, f"got {got!r}")


def check_table_handling() -> None:
    print("\ntable handling")
    md = ("Some prose above the table.\n\n"
          "|Particulars|FY26|FY25|\n|---|---|---|\n|Salaries|242,346|227,898|\n")
    kinds = [k for k, _ in blocks_of_page(md)]
    check("a pipe table is parsed as one table block", kinds.count("table") == 1, str(kinds))

    rows = "\n".join(["|h1|h2|", "|---|---|"] + [f"|label{i}|{i}|" for i in range(400)])
    parts = split_table(rows)
    check("an oversized table is split", len(parts) > 1, f"{len(parts)} parts")
    check("every split part repeats the header",
          all(p.splitlines()[0].startswith("|h1") for p in parts))
    check("no part grossly exceeds the cap",
          max(len(p) for p in parts) < TABLE_MAX_CHARS * 2,
          f"max {max(len(p) for p in parts)} vs cap {TABLE_MAX_CHARS}")


def main() -> int:
    check_unit_declarations()
    check_statement_scope()
    check_tokenizer()
    check_fiscal_year()
    check_table_handling()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} unit check(s) FAILED: {', '.join(FAILURES[:6])}")
        return 1
    print("all offline unit checks passed")
    return 0


def test_all_checks_pass() -> None:
    """pytest entry point; see the note in the other suites."""
    assert main() == 0, "see the printed report above for the failing checks"


if __name__ == "__main__":
    raise SystemExit(main())
