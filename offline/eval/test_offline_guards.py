"""Offline guardrails: is the corpus fit to be cited?

These check the *data*, before any LLM is involved. Each one exists because the
corresponding failure actually happened during the build.

  1. coverage        - the markdown view must not silently lose a page's text
  2. table integrity - a table row must keep its label and its numbers together
  3. unit presence   - a table chunk must carry the page's unit declaration
  4. citation keys   - every chunk must be locatable by (company, PDF page)
  5. index agreement - the dense index must match the chunk store row for row

Run:  python offline/eval/test_offline_guards.py
Exit code is non-zero if any check fails, so it works in CI or a pre-demo check.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from offline.settings import (CHUNKS_JSONL, COMPANIES, DOCS_DIR,
                              MIN_MD_COVERAGE, PAGES_JSONL,
                              available_embed_models, emb_path)

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def main() -> int:
    pages = [json.loads(l) for l in open(PAGES_JSONL)]
    chunks = [json.loads(l) for l in open(CHUNKS_JSONL)]
    print(f"corpus: {len(pages)} pages, {len(chunks)} chunks\n")

    # 1 --------------------------------------------------------------- coverage
    low = [p for p in pages if p["low_coverage"]]
    rescued = {(c["company"], c["pdf_page"]) for c in chunks if c["kind"] == "raw"}
    unrescued = [p for p in low if (p["company"], p["pdf_page"]) not in rescued]
    check("every low-coverage page is also indexed from raw text",
          not unrescued,
          f"{len(low)} page(s) below {MIN_MD_COVERAGE} coverage, "
          f"{len(low) - len(unrescued)} rescued")

    check("no company lost a whole report",
          all(any(p["company"] == c for p in pages) for c in COMPANIES))

    # 2 -------------------------------------------------- table row integrity
    # A pipe row that contains digits must also contain a non-numeric label,
    # otherwise the numbers have been detached from what they measure.
    bad_rows, checked = [], 0
    for c in chunks:
        if c["kind"] != "table":
            continue
        for line in c["text"].splitlines():
            if not line.strip().startswith("|") or set(line) <= set("|-: "):
                continue
            cells = [x.strip() for x in line.strip("|").split("|")]
            if not any(re.search(r"\d", x) for x in cells):
                continue
            checked += 1
            if not any(re.search(r"[A-Za-z]{3}", x) for x in cells):
                bad_rows.append((c["chunk_id"], line[:60]))
    # Some genuine rows are all-numeric (a year header, a continuation row), so
    # this is a rate check rather than an absolute one.
    rate = len(bad_rows) / checked if checked else 0
    check("table rows keep a text label beside their numbers",
          rate < 0.35, f"{len(bad_rows)}/{checked} unlabelled rows ({rate:.1%})")

    # 3 ------------------------------------------------------- unit declaration
    # The Wipro regression: a P&L table whose chunk carried no unit at all, so
    # 926,240 INR million was reported as INR crore - a 10x error.
    # Scope this to chunks that actually state an AMOUNT. Matching every chunk
    # containing the phrase swept in BRSR energy/water-intensity tables, auditor
    # report indexes and tables of contents, which mention "revenue from
    # operations" as a denominator or a heading and have no unit to carry. The
    # chunks that matter are the ones a figure would be cited from.
    unit_re = re.compile(r"crore|million|lakh|billion|thousand", re.I)
    amount_re = re.compile(r"\d{1,3}(?:,\d{2,3})+")        # 1,78,650 / 926,240
    # The BRSR sustainability tables use "revenue from operations" as the
    # DENOMINATOR of an intensity ratio and correctly carry GJ, kilolitres or
    # tonnes instead of a currency unit. They are not pages a money figure
    # would ever be cited from, so they are out of this guard's scope.
    not_financial_re = re.compile(
        r"intensity|energy consum|water (consum|withdraw|discharg)|waste|"
        r"greenhouse|scope [123]|emission|turnover ratio|purchasing power parity",
        re.I)
    pnl = [c for c in chunks
           if c["kind"] == "table"
           and re.search(r"revenue from operations", c["text"], re.I)
           and amount_re.search(c["text"])
           and not not_financial_re.search(c["text"])]
    with_unit = [c for c in pnl if unit_re.search(c["text"])]
    rate = len(with_unit) / len(pnl) if pnl else 0
    check("chunks stating a revenue amount carry a unit",
          len(pnl) > 0 and rate >= 0.90,
          f"{len(with_unit)}/{len(pnl)} ({rate:.0%})")

    # 4 ------------------------------------------------------------- citations
    missing = [c["chunk_id"] for c in chunks
               if not c.get("company") or not isinstance(c.get("pdf_page"), int)]
    check("every chunk is citable by (company, PDF page)", not missing,
          f"{len(missing)} chunk(s) missing citation keys")

    page_keys = {(p["company"], p["pdf_page"]) for p in pages}
    orphans = [c["chunk_id"] for c in chunks
               if (c["company"], c["pdf_page"]) not in page_keys]
    check("no chunk cites a page that does not exist", not orphans,
          f"{len(orphans)} orphan(s)")

    # 4b --------------------------------------------- register <-> corpus agree
    # The "drop a PDF and run offline" workflow fails silently if the register
    # and the built data disagree: a renamed company would leave chunks nobody
    # can route to, and a newly dropped PDF would never be ingested. Both
    # directions are checked.
    from offline.settings import SOURCES
    registered = {s_["company"] for s_ in SOURCES}
    in_corpus = {p["company"] for p in pages}
    check("every registered report was ingested",
          not (registered - in_corpus),
          f"missing from data: {sorted(registered - in_corpus)}")
    check("every ingested report is in the register",
          not (in_corpus - registered),
          f"not in config/sources.yaml: {sorted(in_corpus - registered)}")

    files_registered = {s_["file"] for s_ in SOURCES}
    files_on_disk = {f.name for f in DOCS_DIR.glob("*.pdf")}
    check("every PDF in DOCs/ is registered",
          not (files_on_disk - files_registered),
          f"unregistered PDFs (run offline/discover.py): "
          f"{sorted(files_on_disk - files_registered)}")

    # 5 ----------------------------------------------------------- index shape
    for model in available_embed_models():
        path = emb_path(model)
        if not path.exists():
            continue
        vecs = np.load(path, mmap_mode="r")
        check(f"dense index [{model}] matches the chunk store",
              vecs.shape[0] == len(chunks), f"{vecs.shape} vs {len(chunks)} chunks")
        norms = np.linalg.norm(np.asarray(vecs[:256]), axis=1)
        check(f"dense index [{model}] is L2-normalised",
              bool(np.abs(norms - 1).max() < 1e-3),
              f"max |norm-1| = {float(np.abs(norms - 1).max()):.2e} over 256 rows")

    print()
    if FAILURES:
        print(f"{len(FAILURES)} offline guardrail(s) FAILED: {', '.join(FAILURES)}")
        return 1
    print("all offline guardrails passed")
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
