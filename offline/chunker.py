"""Stage 2 - page records -> retrieval chunks.

Design decisions that matter for this use case:
  * A markdown table is NEVER split across chunks unless it is very large, and
    then it is split by rows with the header row repeated. Splitting a table
    mid-row is the single fastest way to make a RAG system quote a number
    against the wrong label.
  * Each table chunk carries the nearest heading AND the paragraph immediately
    above it, because in annual reports the units ("INR million", "USD mn",
    "% of revenue") usually live in that sentence, not in the table.
  * The embedded text is prefixed with company / report / page / section so a
    question like "Wipro attrition" is pulled toward Wipro's pages even before
    metadata filtering is applied.
  * Pages where the markdown view lost text (md_coverage < 0.80) additionally
    contribute raw-text chunks, so nothing in the corpus is unreachable.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):          # allow `python offline/ingest.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json
import re
import sys
from pathlib import Path

from offline.settings import (CHUNK_CHARS, CHUNK_OVERLAP, CHUNKS_JSONL,
                              MIN_CHUNK_CHARS, PAGES_JSONL, TABLE_MAX_CHARS)

HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s*(.+?)\s*$")
TABLE_LINE_RE = re.compile(r"^\s*\|")

# Unit declarations such as "(` in millions, except share data)" or
# "(All amounts in crores of ₹)". These sit anywhere on the page - often in a
# corner the layout engine emits far from the table - yet they are what makes a
# figure mean anything. Wipro's consolidated P&L (PDF p.284) is the worked
# example: the page says "(I in millions, except share and per share data)" but
# that line fell outside the table block, so the extractor had no unit and
# guessed "INR crore" for 926,240 - a 10x overstatement that the magnitude
# check could not catch, because 926,240 crore is not absurd on its face.
UNIT_DECL_RE = re.compile(
    r"(?:(?:all\s+)?amounts?\s+in\s+|\b(?:in|of)\s+)"
    r"(crores?|millions?|lakhs?|billions?|thousands?)\b"
    r"|(?:₹|`?I`?|INR|Rs\.?|US\$|USD)\s*(?:in\s+)?"
    r"(crores?|millions?|lakhs?|billions?)\b",
    re.I,
)


# Standalone vs consolidated. A figure's statement scope matters as much as its
# unit: Infosys prints 1,48,819 crore standalone and 1,78,650 crore
# consolidated, and presenting one as the other misstates the company by 20%.
# Measured failure: asked to compare three companies, the answerer cited
# Infosys PDF p.254 - which declares "standalone" and says "the Company" nine
# times - and labelled the figure consolidated. The chunk carrying the number
# contained no scope word at all, exactly as it earlier contained no unit.
#
# Two signals, strongest first:
#   1. an explicit running header ("Notes to the Consolidated Financial
#      Statements", "STANDALONE FINANCIAL STATEMENT UNDER IND AS", ...)
#   2. Indian reporting convention - "the Company" is the standalone entity,
#      "the Group" is the consolidated one. Used only when it is lopsided.
SCOPE_HEADER_RE = re.compile(
    r"(?i)(standalone|consolidated)\s+"
    r"(financial statements?|statement of profit and loss|balance sheet)")
ENTITY_RE = {"standalone": re.compile(r"(?i)\bthe Company\b"),
             "consolidated": re.compile(r"(?i)\bthe Group\b")}


BOTH_SCOPES = "consolidated and standalone (both shown on this page)"

# A combined highlights table announces itself with the two words as bare COLUMN
# HEADERS, each on its own line. Counting every occurrence instead misses it,
# because narrative prose on the same page ("on a consolidated basis, revenue
# was ...") outnumbers the headers - on one page 5 to 1, which labelled a
# two-column table "consolidated" and hid the standalone column.
_BARE_SCOPE_LINE = re.compile(r"^[\s*_`~|:]*(standalone|consolidated)[\s*_`~|:]*$", re.I)


def _bare_scope_headers(text: str) -> set[str]:
    out: set[str] = set()
    for line in text.splitlines():
        m = _BARE_SCOPE_LINE.match(line)
        if m:
            out.add(m.group(1).lower())
    return out


def scope_declaration(md: str, raw: str = "") -> str:
    """'standalone' / 'consolidated' / BOTH_SCOPES / '' if the page does not say.

    BOTH matters as much as either. Financial-highlights tables routinely print
    the consolidated and standalone columns side by side - HCLTech's shows
    1,30,144 next to 55,031, Infosys's 1,78,650 next to 1,48,819 - and an
    earlier version of this function labelled those pages with whichever word it
    happened to match first, which is exactly the mislabel it was written to
    prevent. Saying "both are shown here" warns the model to pick a column;
    asserting one scope invites a 2-3x error.
    """
    text = (md or "") + "\n" + (raw or "")
    headers = {m.group(1).lower() for m in SCOPE_HEADER_RE.finditer(text)}
    n_std = len(re.findall(r"(?i)\bstandalone\b", text))
    n_con = len(re.findall(r"(?i)\bconsolidated\b", text))

    # "both" is decided BEFORE any single header wins. A page can carry the
    # heading "Consolidated Financial Statements" and still print a standalone
    # column beside it - Infosys's highlights page mentions each scope about
    # equally often - and trusting the heading there reintroduces the mislabel.
    if len(headers) > 1:
        return BOTH_SCOPES
    if len(_bare_scope_headers(text)) > 1:          # side-by-side columns
        return BOTH_SCOPES
    if n_std and n_con and min(n_std, n_con) >= max(n_std, n_con) * 0.3:
        return BOTH_SCOPES
    if len(headers) == 1:
        return next(iter(headers))
    if n_std >= 3 and not n_con:
        return "standalone"
    if n_con >= 3 and not n_std:
        return "consolidated"
    if n_std and n_con:
        return "standalone" if n_std > n_con else "consolidated"

    # the entity-language fallback: "the Company" is the standalone entity,
    # "the Group" the consolidated one. Only when it is lopsided.
    c = len(ENTITY_RE["standalone"].findall(text))
    g = len(ENTITY_RE["consolidated"].findall(text))
    if c >= 3 and g == 0:
        return "standalone"
    if g >= 3 and c == 0:
        return "consolidated"
    return ""


def unit_declarations(md: str, raw: str = "", limit: int = 2) -> list[str]:
    """Short snippets from the page that declare the units used by its tables."""
    out: list[str] = []
    for text in (md, raw):
        if not text:
            continue
        for line in text.splitlines():
            ln = re.sub(r"[*_`~|]+", " ", line).strip()
            if not ln or len(ln) > 160:
                continue
            if UNIT_DECL_RE.search(ln) and re.search(r"crore|million|lakh|billion|thousand", ln, re.I):
                snippet = re.sub(r"\s{2,}", " ", ln)[:140]
                if snippet not in out:
                    out.append(snippet)
            if len(out) >= limit:
                return out
    return out


def clean_heading(text: str) -> str:
    return re.sub(r"[*_`]+", "", text).strip()


def blocks_of_page(md: str):
    """Yield ('heading'|'table'|'prose', text) blocks in reading order."""
    lines = md.splitlines()
    i, n = 0, len(lines)
    buf: list[str] = []
    while i < n:
        line = lines[i]
        if TABLE_LINE_RE.match(line):
            if buf:
                yield ("prose", "\n".join(buf).strip())
                buf = []
            tbl = []
            while i < n and (TABLE_LINE_RE.match(lines[i]) or lines[i].strip() == ""):
                if lines[i].strip() == "":
                    # blank line ends the table unless the next line continues it
                    if i + 1 < n and TABLE_LINE_RE.match(lines[i + 1]):
                        i += 1
                        continue
                    break
                tbl.append(lines[i])
                i += 1
            if tbl:
                yield ("table", "\n".join(tbl).strip())
            continue
        m = HEADING_RE.match(line)
        if m:
            if buf:
                yield ("prose", "\n".join(buf).strip())
                buf = []
            yield ("heading", clean_heading(m.group(2)))
            i += 1
            continue
        buf.append(line)
        i += 1
    if buf:
        yield ("prose", "\n".join(buf).strip())


def split_table(tbl: str) -> list[str]:
    """Split an oversized table by rows, repeating the header rows."""
    if len(tbl) <= TABLE_MAX_CHARS:
        return [tbl]
    rows = tbl.splitlines()
    header = rows[:2] if len(rows) > 2 else rows[:1]
    body = rows[len(header):]
    out, cur = [], []
    for r in body:
        cur.append(r)
        if len("\n".join(header + cur)) >= TABLE_MAX_CHARS:
            out.append("\n".join(header + cur))
            cur = []
    if cur:
        out.append("\n".join(header + cur))
    return out


def split_prose(text: str) -> list[str]:
    """Paragraph-aware windowing with character overlap."""
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    if len(text) <= CHUNK_CHARS:
        return [text]
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    out, cur = [], ""
    for p in paras:
        if len(p) > CHUNK_CHARS:                      # a single huge paragraph
            if cur:
                out.append(cur)
                cur = ""
            for s in range(0, len(p), CHUNK_CHARS - CHUNK_OVERLAP):
                out.append(p[s: s + CHUNK_CHARS])
            continue
        if len(cur) + len(p) + 2 <= CHUNK_CHARS:
            cur = f"{cur}\n\n{p}" if cur else p
        else:
            out.append(cur)
            tail = cur[-CHUNK_OVERLAP:] if CHUNK_OVERLAP else ""
            cur = (tail + "\n\n" + p).strip() if tail else p
    if cur:
        out.append(cur)
    return out


def embed_text_for(rec: dict) -> str:
    return (
        f"{rec['company']} | {rec['report_title']} ({rec['fiscal_year']}) | page {rec['pdf_page']}\n"
        f"Section: {rec['section'] or '(none)'}\n\n{rec['text']}"
    )


def chunk_page(page: dict, counter: list[int]) -> list[dict]:
    chunks: list[dict] = []
    section = ""
    prev_prose = ""
    units = unit_declarations(page.get("text_md") or "", page.get("text_raw") or "")
    scope = scope_declaration(page.get("text_md") or "", page.get("text_raw") or "")

    def new(kind: str, text: str, caption: str = "") -> None:
        if len(text.strip()) < MIN_CHUNK_CHARS and kind != "table":
            return
        counter[0] += 1
        body = (f"{caption}\n\n{text}" if caption else text).strip()
        rec = {
            "chunk_id": f"C{counter[0]:06d}",
            "company": page["company"],
            "report_title": page["report_title"],
            "fiscal_year": page["fiscal_year"],
            "file": page["file"],
            "pdf_page": page["pdf_page"],
            "printed_page": page["printed_page"],
            "section": section,
            "kind": kind,
            "text": body,
        }
        rec["embed_text"] = embed_text_for(rec)
        chunks.append(rec)

    for kind, text in blocks_of_page(page.get("text_md") or ""):
        if kind == "heading":
            section = text
        elif kind == "table":
            cap_bits = [b for b in (section, prev_prose[-300:]) if b]
            caption = "Context: " + " / ".join(cap_bits) if cap_bits else ""
            if units:
                caption = (caption + "\n" if caption else "") + "Units on this page: " + " | ".join(units)
            if scope:
                caption = ((caption + "\n" if caption else "")
                           + f"Statement scope on this page: {scope}")
            for part in split_table(text):
                new("table", part, caption)
        else:
            for part in split_prose(text):
                new("prose", part)
            if text.strip():
                prev_prose = text.strip()

    if page.get("low_coverage"):
        section = "(raw text view)"
        for part in split_prose(page.get("text_raw") or ""):
            new("raw", part)
    return chunks


def main() -> None:
    pages = [json.loads(l) for l in open(PAGES_JSONL)]
    counter = [0]
    all_chunks: list[dict] = []
    for p in pages:
        all_chunks.extend(chunk_page(p, counter))

    with open(CHUNKS_JSONL, "w") as fh:
        for c in all_chunks:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    import collections
    by_kind = collections.Counter(c["kind"] for c in all_chunks)
    by_co = collections.Counter(c["company"] for c in all_chunks)
    lens = sorted(len(c["text"]) for c in all_chunks)
    print(f"[chunk] {len(all_chunks)} chunks from {len(pages)} pages -> {CHUNKS_JSONL}")
    print(f"[chunk] by kind: {dict(by_kind)}")
    print(f"[chunk] by company: {dict(by_co)}")
    if lens:
        print(f"[chunk] chars  p50={lens[len(lens)//2]}  p90={lens[int(len(lens)*0.9)]}  max={lens[-1]}")


if __name__ == "__main__":
    main()
