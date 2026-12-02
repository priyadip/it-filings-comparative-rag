"""Online guardrails: do the four refusal and verification guards hold?

No LLM is called — these test the guard functions directly, so they are cheap
and can run before every demo. Every case here is a failure that really
occurred, kept as a regression test.

  G0   out-of-scope company    — 'TCS', 'Accenture'
  G0b  out-of-scope intent     — prediction, broker commentary, advice, period
  G2   quote verification      — swapped figures, truncated numbers, markdown
       and the two false *rejections* that had to be fixed

Run:  python online/eval/test_guards.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from offline.settings import COMPANIES
from online.guards import (CORPUS_WIDE, IN_SCOPE, OUT_OF_SCOPE,
                           is_corpus_wide, out_of_scope_intent,
                           scope_decision, verify_quote)

GOLD = Path(__file__).resolve().parents[2] / "offline" / "eval" / "gold_questions.json"
FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


# --------------------------------------------------------------------- G0 / G0b
def check_scope_guards() -> None:
    print("G0 / G0b — scope")
    gold = json.loads(GOLD.read_text())

    # Every unanswerable question must be caught by one of the two scope guards.
    for q in gold["unanswerable"]:
        caught = (scope_decision(q["question"])[0] == OUT_OF_SCOPE
                  or bool(out_of_scope_intent(q["question"])))
        check(f"{q['id']} refused by a scope guard", caught, q["question"][:58])

    # ...and no answerable question may be caught by either.
    for q in gold["answerable"]:
        intent = out_of_scope_intent(q["question"])
        decision = scope_decision(q["question"])[0]
        check(f"{q['id']} NOT falsely refused",
              not intent and decision != OUT_OF_SCOPE,
              (intent or decision)[:60] if (intent or decision == OUT_OF_SCOPE) else "")

    # Scope is inverted, so a company the system was never told about is
    # refused simply because it is not in the register. These names appear in
    # no list anywhere in the project.
    # Fictional on purpose. Because scope is an allowlist derived from the
    # register, a real peer behaves identically - there is no list to be on, so
    # naming one here would prove nothing extra and would plant a company name
    # in the project.
    for fake in ("Acme Technologies", "Globex Consulting", "Initech",
                 "Umbrella Systems", "Soylent Consulting Services"):
        check(f"an unknown company ({fake}) is out of scope",
              scope_decision(f"How many employees does {fake} have?")[0] == OUT_OF_SCOPE)

    # A question about the corpus as a whole must still be answered.
    for q in ("Which company reports the highest attrition?",
              "Compare the five companies on operating margin.",
              "Which of the reports discloses the largest headcount?",
              "What is the lowest margin across the companies?"):
        check("a corpus-wide question is not refused",
              scope_decision(q)[0] == CORPUS_WIDE, q[:52])

    # Report vocabulary must not be mistaken for a company - with a named
    # company present these resolve in-scope, and the old vocabulary list is gone.
    co = COMPANIES[0]
    for phrase in (f"What does Ind AS require of {co} per the Board of Directors report?",
                   f"Compare {co} revenue by geography in North America and Europe",
                   f"What is {co}'s EBITDA margin per the Management Discussion and Analysis?"):
        check("report vocabulary does not break scope detection",
              scope_decision(phrase)[0] == IN_SCOPE, phrase[:50])

    # The period rule must stay generous: reports print multi-year tables.
    co = COMPANIES[0]
    check("a legitimate multi-year question is not refused",
          not out_of_scope_intent(f"How has {co}'s EPS moved since FY22?"))
    check("an out-of-period question is refused",
          bool(out_of_scope_intent(f"What was {co}'s revenue in FY2010?")))


# -------------------------------------------------------------------------- G2
def check_quote_verification() -> None:
    print("\nG2 — quote and number verification")
    chunk = ("Revenue from operations in the year ended 31 March 2026 increased by 11.2% "
             "to 130,144 crores from 117,055 crores in the year ended 31 March 2025, "
             "driven by growth across all three business segments.")
    table = "|**Particulars**|**Note**|**Year ended**|\n|Revenue from operations|2.18|1,78,650|1,62,990|"
    infographic = "Voluntary Attrition (excluding DOP) (%)<br>FY26 13.8<br>FY25 15.0<br>FY24 14.2"

    cases = [
        # (name, quote, chunk, expected)
        ("exact prose quote verifies", "increased by 11.2% to 130,144 crores", chunk, True),
        # the attack the number check exists for: long quote, one figure swapped
        ("swapped figure rejected",
         "Revenue from operations in the year ended 31 March 2026 increased by 11.2% to "
         "140,144 crores from 117,055 crores in the year ended 31 March 2025", chunk, False),
        ("invented growth rate rejected",
         "Revenue from operations increased by 15.9% to 130,144 crores", chunk, False),
        ("reworded quote still verifies",
         "Revenue grew 11.2% to 130,144 crores driven by growth across all three "
         "business segments", chunk, True),
        ("markdown table row verifies",
         "Revenue from operations|2.18|1,78,650|1,62,990", table, True),
        ("bold markup does not block verification",
         "**Revenue from operations** 1,78,650", table, True),
        # the false REJECTION that had to be fixed: whitespace-joined digits
        ("figure beside a year label verifies (FY26 13.8)",
         "Voluntary Attrition (excluding DOP) (%) FY26 13.8", infographic, True),
        ("too-short quote rejected", "13.8", infographic, False),
        ("number absent from the page rejected",
         "Voluntary attrition for FY26 was 17.1", infographic, False),
    ]
    for name, quote, text, expected in cases:
        ok, why = verify_quote(quote, text)
        check(name, ok == expected, f"got {ok} ({why})")


def main() -> int:
    check_scope_guards()
    check_quote_verification()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} guardrail check(s) FAILED: {', '.join(FAILURES[:6])}")
        return 1
    print("all online guardrails passed")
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
