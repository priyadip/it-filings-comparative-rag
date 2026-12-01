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
import json
import re
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from config import DOCS_DIR, SOURCES  # noqa: E402

GOLD = Path(__file__).parent / "gold_questions.json"

# question id -> {company: defining figure, or several figures}
#
# A15 is the cautionary entry. It was first anchored to "4,763.8" - LTIMindtree's
# total USD revenue - for a question about revenue BY GEOGRAPHY. That is simply
# the wrong anchor: the geography disclosure lives in the MD&A chart (the
# 73.4 / 14.9 / 11.7 split and the +4.0% / +12.4% / +11.6% growth rates, both on
# PDF p.100) and in the segment note (absolute figures, PDF p.257, which the old
# anchor never listed). The system cited p.100 and p.257 and was scored as half
# wrong for it. The anchor is corrected here; the system's answer was right.
ANCHORS: dict[str, dict[str, str | list[str]]] = {
    "A1":  {"HCLTech": "130,144"},
    "A2":  {"Infosys": "1,78,650"},
    "A3":  {"LTIMindtree": "423,076"},
    "A4":  {"Wipro": "926,240"},
    "A5":  {"Tech Mahindra": "568,154"},
    "A6":  {"Infosys": "1,78,650", "Wipro": "926,240", "HCLTech": "130,144"},
    "A7":  {"HCLTech": "12.5"},
    "A8":  {"Tech Mahindra": "12.1"},
    "A9":  {"LTIMindtree": "13.3"},
    "A10": {"Tech Mahindra": "147,623"},
    "A11": {"HCLTech": "2,27,181"},
    "A12": {"HCLTech": "12.5", "Tech Mahindra": "12.1", "LTIMindtree": "13.3"},
    "A15": {"LTIMindtree": ["73.4", "310,583"]},
}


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
        anchors = ANCHORS.get(q["id"])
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
