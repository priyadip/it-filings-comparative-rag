"""Expand gold_pages to EVERY page that carries the defining figure.

Recall@k is only meaningful if the gold set is complete. A figure such as
HCLTech's revenue of 130,144 is printed on 15 pages (MD&A, financial
highlights, the consolidated P&L, the segment note...), and retrieving any of
them is a correct retrieval. Hand-listing a few pages would score a correct
hit as a miss, so the gold pages are derived mechanically from the PDFs and
written back into gold_questions.json.

Usage:  python eval/build_gold_pages.py            # rewrite gold_pages
        python eval/build_gold_pages.py --check     # verify only, no write
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
import re
import sys
from pathlib import Path

import pymupdf

from offline.settings import DOCS_DIR, SOURCES

GOLD = Path(__file__).parent / "gold_questions.json"

# Ground truth lives in gold_questions.json (the `anchors` field of each
# question), not in this file: adding a company's questions must not require a
# code change. A15 is the cautionary entry - it was first anchored to the total
# USD revenue for a question about revenue BY GEOGRAPHY, which scored a correct
# answer as half wrong until the anchor was fixed.
def anchors_for(q: dict) -> dict[str, str | list[str]]:
    return q.get("anchors") or {}


def flat_pages(company: str) -> list[str]:
    src = next(s for s in SOURCES if s["company"] == company)
    doc = pymupdf.open(DOCS_DIR / src["file"])
    out = [re.sub(r"[,\s ]", "", doc[i].get_text()) for i in range(doc.page_count)]
    doc.close()
    return out


def main() -> None:
    check_only = "--check" in sys.argv
    gold = json.loads(GOLD.read_text())
    cache: dict[str, list[str]] = {}
    for q in gold["answerable"]:
        anchors = anchors_for(q)
        if not anchors:
            continue
        new: dict[str, list[int]] = {}
        for company, nums in anchors.items():
            if company not in cache:
                cache[company] = flat_pages(company)
            if isinstance(nums, str):
                nums = [nums]
            hits: set[int] = set()
            for num in nums:
                target = re.sub(r"[,\s]", "", num)
                found = [i + 1 for i, t in enumerate(cache[company]) if target in t]
                if not found:
                    print(f"!! {q['id']} {company}: {num} NOT FOUND in the PDF")
                hits.update(found)
            new[company] = sorted(hits)
        old = q.get("gold_pages") or {}
        missing = {c: sorted(set(old.get(c, [])) - set(new.get(c, []))) for c in old}
        missing = {c: v for c, v in missing.items() if v}
        if missing:
            print(f"!! {q['id']}: hand-listed pages not confirmed by search: {missing}")
        print(f"{q['id']:4s} " + "  ".join(f"{c}:{len(p)}pp" for c, p in new.items()))
        q["gold_pages"] = new
    if not check_only:
        GOLD.write_text(json.dumps(gold, indent=2, ensure_ascii=False) + "\n")
        print(f"\nwrote {GOLD}")


if __name__ == "__main__":
    main()
