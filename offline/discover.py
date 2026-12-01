"""Stage 0 - register any new PDF in DOCs/ automatically.

The point: adding a company should be **drop the PDF in `DOCs/` and run the
offline pipeline**. Nothing else. This module reads whatever is in `DOCs/`,
infers what it needs from each PDF, and merges new entries into
`config/sources.yaml`, leaving existing entries (including hand-edits) alone.

What is inferred, and from where:

  company       PDF metadata title/author if it looks like a name, else the most
                prominent organisation-looking name on the cover pages, else the
                filename. Always printable back to the user for correction.
  report_title  metadata title, else "<company> Annual Report <fy>".
  fiscal_year   "year ended March 31, 2026" / "FY2026" / "2025-26" in the text.
  inr_unit      THE IMPORTANT ONE, and the one that is genuinely data-driven:
                the dominant currency unit declared on the pages that carry the
                financial statements ("(All amounts in crores of ₹)" vs
                "(` in millions)"). Getting this wrong overstates a company by
                10x, so it is counted across pages rather than guessed once.
  aliases       generated from the name: the full name, the name without
                spaces, its first token, and its acronym.

Nothing here is company-specific; it works on whatever PDFs are present.

Usage:  python offline/discover.py            # merge new PDFs into the register
        python offline/discover.py --dry-run  # show what would be added
        python offline/discover.py --rebuild  # re-infer EVERY pdf (overwrites)
"""
from __future__ import annotations

import argparse
import collections
import re
import sys
from datetime import date
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pymupdf
import yaml

from offline.chunker import unit_declarations
from offline.settings import CONFIG_DIR, DOCS_DIR

SOURCES_YAML = CONFIG_DIR / "sources.yaml"

# "year ended March 31, 2026" is authoritative and weighted highest. A span like
# "2025-26" names the year it ENDS in, so it contributes 2026, not 2025 - reading
# it as the start year put four of five reports a year out.
FY_PATTERNS: list[tuple[re.Pattern[str], int, int]] = [
    (re.compile(r"year\s+ended\s+(?:31\s+)?March\s*,?\s*31?,?\s*(20\d{2})", re.I), 0, 6),
    (re.compile(r"\b(20\d{2})\s*[-–/]\s*(\d{2})\b"), 1, 3),       # 2025-26 -> 2026
    (re.compile(r"\bFY\s*-?\s*(20\d{2})\b", re.I), 0, 2),
    (re.compile(r"\bFY\s*-?\s*(\d{2})\b", re.I), 0, 2),
]
LEGAL_SUFFIX = re.compile(
    r"\s*\b(limited|ltd\.?|private|pvt\.?|inc\.?|plc|llp|corporation|corp\.?)\b\s*$", re.I)
NOISE = re.compile(r"(annual|integrated|report|20\d{2}|[-_–]|\.pdf|fy)", re.I)


def _fiscal_year(text: str) -> str:
    """The fiscal year this report covers, as FY<end-year>."""
    votes: collections.Counter[int] = collections.Counter()
    for rx, use_end, weight in FY_PATTERNS:
        for m in rx.finditer(text):
            if use_end:                       # "2025-26": take the end year
                start = int(m.group(1))
                v = (start // 100) * 100 + int(m.group(2))
                if v < start:
                    v += 100
            else:
                v = int(m.group(1))
            if v < 100:
                v += 2000
            if 1990 <= v <= date.today().year + 1:
                votes[v] += weight
    if not votes:
        return ""
    best = max(votes, key=lambda y: (votes[y], y))
    return f"FY{best}"


def _company_from_metadata(doc) -> str:
    # "author" is deliberately NOT used: on one report it is the name of the
    # person who produced the PDF, which was registered as the company.
    for key in ("title", "subject"):
        v = (doc.metadata or {}).get(key) or ""
        v = NOISE.sub(" ", v)
        v = re.sub(r"\s{2,}", " ", v).strip(" -–|,")
        if 2 < len(v) <= 40 and not v.isdigit():
            return LEGAL_SUFFIX.sub("", v).strip()
    return ""


def _filename_tokens(pdf: Path) -> list[str]:
    """Words in the filename that could be part of a company name."""
    stem = re.sub(r"[-_.]+", " ", pdf.stem.lower())
    stem = NOISE.sub(" ", stem)
    drop = {"ar", "ir", "tml", "limited", "ltd", "the", "and", "of"}
    return [t for t in stem.split() if len(t) > 1 and t not in drop]


def _company_from_cover(doc, pdf: Path, pages: int = 8) -> str:
    """The repeated cover-page name that matches the filename.

    Anchoring on the filename is what makes this reliable: a cover page is full
    of capitalised prose ("CORPORATE OVERVIEW" won on one report), but the name
    that is BOTH frequent on the cover AND present in the filename is almost
    always the company.
    """
    tokens = _filename_tokens(pdf)
    counts: collections.Counter[str] = collections.Counter()
    for i in range(min(pages, doc.page_count)):
        for m in re.finditer(r"\b([A-Z][A-Za-z&.]{2,}(?:\s+[A-Z][A-Za-z&.]{2,}){0,2})\b",
                             doc[i].get_text()):
            cand = m.group(0).strip()
            if NOISE.search(cand) or len(cand) < 3 or len(cand) > 30:
                continue
            counts[cand] += 1

    def matches_filename(cand: str) -> bool:
        flat = re.sub(r"[^a-z]", "", cand.lower())
        return any(t in flat or flat.startswith(t[:4]) for t in tokens if len(t) > 2)

    anchored = [(c, n) for c, n in counts.most_common(60) if matches_filename(c)]
    if not anchored:
        return ""
    # Most frequent on the cover wins, tie-broken by length. Reaching deeper
    # into the report to find a "fuller" name was tried and was worse: it
    # returned subsidiaries and phrases ("Infosys Singapore Pte", "HCLTech
    # Career Shaper"), because the statutory pages name every group entity.
    best = max(anchored, key=lambda it: (it[1], len(it[0])))[0]
    return LEGAL_SUFFIX.sub("", re.sub(r"\s+", " ", best)).strip()


def _company_fallback(pdf: Path) -> str:
    toks = _filename_tokens(pdf)
    return " ".join(t.capitalize() for t in toks[:3]) if toks else pdf.stem


def _inr_unit(doc, sample: int = 80) -> str:
    """Dominant currency unit declared on this report's financial pages.

    Counted, not guessed: a report declares its unit on every statement page,
    and mislabelling crore as million (or the reverse) is a 10x error.
    """
    votes: collections.Counter[str] = collections.Counter()
    hits = 0
    for i in range(doc.page_count):
        text = doc[i].get_text()
        if "revenue from operations" not in text.lower() and "balance sheet" not in text.lower():
            continue
        for decl in unit_declarations(text, text, limit=3):
            low = decl.lower()
            if "crore" in low:
                votes["INR crore"] += 1
            elif "million" in low or "mn" in low:
                votes["INR million"] += 1
            elif "lakh" in low:
                votes["INR lakh"] += 1
        hits += 1
        if hits >= sample:
            break
    return votes.most_common(1)[0][0] if votes else "INR crore"


def _aliases(company: str) -> list[str]:
    low = company.lower()
    out = {low, low.replace(" ", ""), low.replace(".", "")}
    tokens = [t for t in re.split(r"\s+", low) if len(t) > 2]
    if tokens:
        out.add(tokens[0])
    if len(tokens) > 1:
        out.add("".join(t[0] for t in tokens))
    out.add(low + "'s")
    return sorted(x for x in out if len(x) > 2)


def inspect(pdf: Path) -> dict:
    doc = pymupdf.open(pdf)
    cover = "\n".join(doc[i].get_text() for i in range(min(8, doc.page_count)))
    company = (_company_from_cover(doc, pdf) or _company_from_metadata(doc)
               or _company_fallback(pdf))
    company = re.sub(r"\s{2,}", " ", company).strip(" -–|,")
    fy = _fiscal_year(cover) or _fiscal_year(
        "\n".join(doc[i].get_text() for i in range(min(40, doc.page_count))))
    title = (doc.metadata or {}).get("title") or ""
    title = title.strip() or f"{company} Annual Report {fy.replace('FY', '') if fy else ''}".strip()
    unit = _inr_unit(doc)
    out = {
        "company": company,
        "ticker": "",
        "file": pdf.name,
        "report_title": title,
        "fiscal_year": fy or "unknown",
        "fy_end": f"{fy[2:]}-03-31" if fy.startswith("FY") else "",
        "url": "",
        "downloaded": date.today().isoformat(),
        "reporting_currency": f"{unit} / USD mn",
        "inr_unit": unit,
        "pages": doc.page_count,
    }
    doc.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rebuild", action="store_true",
                    help="re-infer every PDF, replacing the register")
    a = ap.parse_args()

    doc = yaml.safe_load(SOURCES_YAML.read_text()) if SOURCES_YAML.exists() else {}
    sources = [] if a.rebuild else list(doc.get("sources") or [])
    aliases = {} if a.rebuild else dict(doc.get("aliases") or {})
    known_files = {s["file"] for s in sources}

    pdfs = sorted(DOCS_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"no PDFs in {DOCS_DIR}")
        return 1

    added = []
    for pdf in pdfs:
        if pdf.name in known_files:
            print(f"  registered   {pdf.name}")
            continue
        info = inspect(pdf)
        pages = info.pop("pages")
        print(f"  NEW          {pdf.name}")
        print(f"               company={info['company']!r} fy={info['fiscal_year']} "
              f"unit={info['inr_unit']} pages={pages}")
        sources.append(info)
        aliases.setdefault(info["company"], _aliases(info["company"]))
        added.append(info["company"])

    if not added:
        print("\nnothing new to register.")
        return 0
    if a.dry_run:
        print(f"\n--dry-run: would add {', '.join(added)}")
        return 0

    doc["sources"] = sources
    doc["aliases"] = aliases
    doc.setdefault("_comment", "Source register. Auto-maintained by offline/discover.py; "
                               "edit freely - existing entries are never overwritten.")
    SOURCES_YAML.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=100))
    print(f"\nregistered {len(added)} report(s): {', '.join(added)}")
    print(f"-> {SOURCES_YAML}")
    print("Review `company`, `fiscal_year` and especially `inr_unit`, then run the pipeline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
