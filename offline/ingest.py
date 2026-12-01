"""Stage 1 - PDF -> per-page records (markdown with tables + raw text).

Why two text views per page?
  * pymupdf4llm (layout engine) reconstructs real markdown tables, so a row's
    label stays attached to its numbers. That is what makes a number citable.
  * plain PyMuPDF get_text() preserves reading order for prose and never
    silently reorders. We keep it as a safety net and as a coverage check:
    if the markdown loses characters vs. raw, the page is flagged and the raw
    text is indexed alongside.

Output: data/pages.jsonl, one JSON object per page.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):          # allow `python offline/ingest.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json
import re
import sys
import time

import pymupdf
import pymupdf4llm

from offline.settings import DOCS_DIR, PAGES_JSONL, SOURCES, TABLE_STRATEGY

PRINTED_PAGE_RE = re.compile(r"(?:^|\n)\s*(\d{1,3})\s*(?:\n|$)")


def count_md_tables(md: str) -> int:
    """Number of markdown table blocks in the page.

    pymupdf4llm 2.2 does not expose a "tables" key in page_chunks mode (the
    keys are metadata/toc_items/page_boxes/text), so the tables are counted
    from the emitted markdown itself: a block of consecutive pipe rows.
    """
    n, inside = 0, False
    for line in md.splitlines():
        is_row = line.lstrip().startswith("|")
        if is_row and not inside:
            n += 1
        inside = is_row
    return n


def printed_page_label(raw_text: str) -> int | None:
    """Best-effort printed (human-visible) page number from header/footer."""
    head, tail = raw_text[:120], raw_text[-120:]
    for zone in (tail, head):
        hits = PRINTED_PAGE_RE.findall(zone)
        if hits:
            try:
                n = int(hits[-1])
                if 1 <= n <= 999:
                    return n
            except ValueError:
                pass
    return None


def ingest_one(src: dict) -> list[dict]:
    path = DOCS_DIR / src["file"]
    doc = pymupdf.open(path)
    t0 = time.time()
    md_pages = pymupdf4llm.to_markdown(
        str(path),
        page_chunks=True,          # one dict per page
        table_strategy=TABLE_STRATEGY,
        show_progress=False,
    )
    print(f"  markdown: {len(md_pages)} pages in {time.time()-t0:.1f}s", flush=True)

    out = []
    for i, mdp in enumerate(md_pages):
        raw = doc[i].get_text("text")
        md = (mdp.get("text") or "").strip()
        n_tables = count_md_tables(md)
        # coverage ratio of alphanumeric characters kept by the markdown view
        def alnum(s):
            return sum(ch.isalnum() for ch in s)
        a_raw, a_md = alnum(raw), alnum(md)
        coverage = (a_md / a_raw) if a_raw else 1.0
        out.append(
            {
                "doc_id": src["company"],
                "company": src["company"],
                "report_title": src["report_title"],
                "fiscal_year": src["fiscal_year"],
                "file": src["file"],
                "pdf_page": i + 1,                     # 1-based PDF page (citable, verifiable)
                "printed_page": printed_page_label(raw),
                "text_md": md,
                "text_raw": raw.strip(),
                "n_tables": n_tables,
                "md_coverage": round(coverage, 3),
                "low_coverage": bool(a_raw > 200 and coverage < 0.80),
            }
        )
    doc.close()
    return out


def main() -> None:
    # Register anything newly dropped into DOCs/ first, so adding a company is
    # "put the PDF there and run the offline pipeline" with no config edit.
    from offline import discover
    discover.main()
    import importlib
    from offline import settings as _s
    importlib.reload(_s)
    sources = _s.SOURCES

    all_pages: list[dict] = []
    for src in sources:
        print(f"[ingest] {src['company']} <- {src['file']}", flush=True)
        pages = ingest_one(src)
        flagged = sum(p["low_coverage"] for p in pages)
        tabs = sum(p["n_tables"] for p in pages)
        print(f"  -> {len(pages)} pages, {tabs} tables detected, {flagged} low-coverage pages", flush=True)
        all_pages.extend(pages)

    with open(PAGES_JSONL, "w") as fh:
        for p in all_pages:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[ingest] wrote {len(all_pages)} page records -> {PAGES_JSONL}")


if __name__ == "__main__":
    main()
