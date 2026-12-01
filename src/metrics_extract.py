"""Stage 6 (R1) - extract comparable metrics, each carrying its report page.

Every value goes through three checks before it is allowed into the chart:

  V1  quote verification   - the model's quote must exist in the cited chunk.
  V2  NUMBER verification  - the extracted number must literally appear in the
                             cited chunk (comma/space-insensitive). This is the
                             check that stops a plausible-but-invented figure
                             from reaching a bar in the chart.
  V3  unit normalisation   - companies report in INR crore (HCLTech, Infosys,
                             Tech Mahindra) or INR million (Wipro, LTIMindtree).
                             Values are converted to one canonical unit and the
                             as-printed value + unit are kept alongside, so the
                             chart can state the mismatch rather than hide it.

Rows that fail any check are still written to data/metrics.csv with
verified=False and the reason, so the failure is visible, not silently dropped.
"""
from __future__ import annotations
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import COMPANIES, METRICS_CSV, METRICS_RAW, SOURCES  # noqa: E402
import llm  # noqa: E402
from answer import build_context, verify_quote  # noqa: E402
from retriever import Retriever  # noqa: E402
from schemas import MetricExtraction  # noqa: E402

# --------------------------------------------------------------------------
METRICS: dict[str, dict] = {
    "revenue_inr": {
        "label": "Revenue from operations",
        "canonical_unit": "INR crore",
        "query": "total revenue from operations for the financial year consolidated statement of profit and loss",
        "hint": "Consolidated revenue from operations for FY2026 (year ended March 31, 2026). "
                "Prefer the consolidated Statement of Profit and Loss or the financial highlights table.",
        # INR crore. The largest of these five is Infosys at 1,78,650 crore, so
        # anything above ~4 lakh crore is a unit error, not a company.
        "plausible": (5_000.0, 400_000.0),
    },
    "revenue_usd": {
        "label": "Revenue",
        "canonical_unit": "USD mn",
        "query": ("revenue in US dollars USD billion dollar revenue growth financial highlights "
                  "IT services revenue constant currency"),
        "hint": (
            "Full-year FY2026 revenue expressed in US dollars. These reports print it on "
            "financial-highlights or spotlight pages in compact forms such as '$14.7B', "
            "'US$20 billion' or '$10.5 bn', often beside the rupee figure, rather than in a "
            "table. Some companies give it for IT Services only, and some qualify it "
            "('over', 'constant currency') - record exactly which in `basis`, and report the "
            "figure as printed."
        ),
        "plausible": (300.0, 60_000.0),
    },
    "op_margin_pct": {
        "label": "Operating / EBIT margin",
        "canonical_unit": "%",
        "query": "operating margin EBIT margin percentage for the year",
        "hint": "FY2026 operating margin or EBIT margin as a percentage. State which one it is in `basis`.",
        "plausible": (1.0, 40.0),
    },
    "headcount": {
        "label": "Total headcount",
        "canonical_unit": "employees",
        "query": "total number of employees headcount as at March 31 2026",
        "hint": "Total employees/headcount at the end of FY2026 (as at March 31, 2026).",
        "plausible": (5_000.0, 1_000_000.0),
    },
    "attrition_pct": {
        "label": "Attrition rate",
        "canonical_unit": "%",
        "query": ("attrition rate percentage voluntary attrition last twelve months IT services "
                  "turnover rate for permanent employees"),
        "hint": (
            "FY2026 attrition rate as a percentage. Some of these reports do not use the word "
            "'attrition' for the headline number: the BRSR section prints it as 'Turnover rate "
            "for permanent employees', split Male / Female / Total across three fiscal years - "
            "in that case take the TOTAL column for fiscal 2026, and read the footnote, which "
            "usually defines it as voluntary attrition. Note in `basis` whether it is voluntary, "
            "LTM, IT services only, or group-wide."
        ),
        "plausible": (2.0, 45.0),
    },
}

SYSTEM = """You extract ONE metric for ONE company from excerpts of that company's annual report.

Rules:
- Use only the SOURCES. If the metric is not printed there, set found = false.
- Report the number EXACTLY as printed (keep the digit grouping, e.g. "1,23,456" or "423,076").
- Never convert, never compute, never estimate. If only a different unit is printed, report that unit.
- Prefer consolidated group figures over standalone, and the current fiscal year over prior years.

Reading annual-report tables - the traps that matter:
- A "Note" or "Note No." column holds CROSS-REFERENCES (2.18, 26, 44), not values. Never
  report a note number as the metric. A revenue figure is a large number; a note number is small.
- Financial statements print the current year and the prior year side by side. Take the column
  for the year ended March 31, 2026.
- The unit is usually in a caption above the table ("(In ` crore)", "(INR in Million)"), not in
  the row. Report the unit from that caption.
- Row labels matter: "Total income" and "Revenue from operations" are different metrics.

In `basis`, say what qualifies the number (consolidated vs standalone, voluntary vs LTM, IT
services only vs group-wide). If the metric is absent, set found = false and give a reason."""


UNIT_FACTORS = {          # -> (canonical unit, multiplier)
    "inr crore": ("INR crore", 1.0),
    "inr crores": ("INR crore", 1.0),
    "rs crore": ("INR crore", 1.0),
    "crore": ("INR crore", 1.0),
    "inr million": ("INR crore", 0.1),
    "inr mn": ("INR crore", 0.1),
    "rs million": ("INR crore", 0.1),
    "million": ("INR crore", 0.1),
    "inr billion": ("INR crore", 100.0),
    "inr lakh": ("INR crore", 0.01),
    "usd million": ("USD mn", 1.0),
    "usd mn": ("USD mn", 1.0),
    "us$ million": ("USD mn", 1.0),
    "usd billion": ("USD mn", 1000.0),
    "usd bn": ("USD mn", 1000.0),
    "%": ("%", 1.0),
    "percent": ("%", 1.0),
    "percentage": ("%", 1.0),
    "employees": ("employees", 1.0),
    "people": ("employees", 1.0),
    "count": ("employees", 1.0),
    "number": ("employees", 1.0),
}


def parse_number(s: str) -> float | None:
    """Parse the figure out of a value as printed.

    Annual reports print headline figures inside currency and magnitude
    decoration - "$14.7B", "US$20 billion", "` 6,385 Million", "13.8%",
    "1,78,650" - and the model reports them that way, as instructed. Take the
    first numeric token and let the separately reported unit carry the
    magnitude ("USD billion" -> x1000 in `normalise`).
    """
    if s is None:
        return None
    t = str(s).strip()
    m = re.search(r"\d[\d,]*(?:\.\d+)?", t)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def normalise(value_printed: str, unit: str, canonical: str):
    """-> (value_float, canonical_unit, note). Returns (None, ...) if unparseable."""
    v = parse_number(value_printed)
    if v is None:
        return None, unit, "unparseable number"
    u = re.sub(r"[^a-z$%& ]", "", (unit or "").lower()).strip()
    u = re.sub(r"\s+", " ", u)
    # longest key first: "usd million" must win over the bare "million" (which
    # maps to INR), otherwise a dollar figure is silently relabelled as rupees.
    for key in sorted(UNIT_FACTORS, key=len, reverse=True):
        canon, mult = UNIT_FACTORS[key]
        if key in u:
            if canon != canonical:
                return v, canon, f"unit {canon} differs from chart unit {canonical}"
            return v * mult, canon, ("converted x%g" % mult) if mult != 1.0 else ""
    return v, unit or "?", f"unrecognised unit {unit!r}"


INR_UNIT = {s["company"]: s["inr_unit"] for s in SOURCES}


def unit_family(unit: str) -> str | None:
    """'crore' / 'million' / 'usd' / 'pct' / 'count', or None if unrecognised."""
    u = (unit or "").lower()
    if "%" in u or "percent" in u:
        return "pct"
    if "usd" in u or "us$" in u or "dollar" in u:
        return "usd"
    for fam in ("crore", "lakh", "billion", "million", "thousand"):
        if fam in u:
            return fam
    if any(w in u for w in ("employee", "people", "headcount", "count", "number")):
        return "count"
    return None


def unit_contradicts_register(company: str, unit: str, canonical: str) -> str:
    """V5 - cross-check the reported unit against the report's own convention.

    Wipro prints its financial statements in INR million; Infosys and HCLTech in
    INR crore. When the unit line falls outside the retrieved chunk the model has
    to guess, and it guessed "INR crore" for Wipro's 926,240 - a 10x error that
    V2 (the digits are on the page) and V4 (926,240 crore is not absurd) both
    wave through. The source register records what each company actually prints,
    so the contradiction is caught deterministically.
    """
    if canonical not in ("INR crore",):
        return ""
    fam = unit_family(unit)
    if fam in (None, "pct", "count", "usd"):
        return ""
    declared = unit_family(INR_UNIT.get(company, ""))
    if declared and fam != declared:
        return (f"unit {unit!r} contradicts {company}'s printed reporting unit "
                f"({INR_UNIT[company]}) per the source register")
    return ""


def numbers_in_text(text: str) -> set[float]:
    """Every number printed in the text, as floats.

    Tokenise the ORIGINAL text; do not strip whitespace first. An earlier
    version flattened all whitespace before matching, which turned "FY26 13.8"
    into "FY2613.8" and then refused to match 13.8 because the character before
    it was a digit. That rejected Wipro's correctly extracted voluntary
    attrition of 13.8% (PDF p.45), where the figure really is printed.
    """
    out: set[float] = set()
    for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", text):
        tok = m.group(0).replace(",", "")
        try:
            out.add(float(tok))
        except ValueError:
            pass
    return out


def number_in_chunk(value_printed: str, chunk_text: str) -> bool:
    """V2 - the value must actually be printed on the cited page.

    Compared numerically, so digit grouping ("1,78,650" vs "178650") and
    trailing zeros ("60" vs "60.0") do not matter, while a truncated figure
    ("24234" for a printed "242346") does not pass.
    """
    v = parse_number(value_printed)
    if v is None:
        return False
    pool = numbers_in_text(chunk_text)
    if v in pool:
        return True
    # tolerate rounding in the LAST printed digit only (e.g. 17.9 vs 17.94)
    return any(abs(v - x) <= max(abs(v), abs(x)) * 1e-4 for x in pool)


def extract_one(company: str, metric: str, retriever: Retriever) -> dict:
    spec = METRICS[metric]
    # 6 passages, tightly budgeted: a single metric for a single company needs
    # far less context than an open question, and the token-per-minute cap is
    # the binding constraint on how fast all 25 extractions finish.
    chunks, diag = retriever.search(
        f"{company} {spec['query']}", top_k=6, companies=[company], do_rerank=True
    )
    row = {
        "company": company, "metric": metric, "metric_label": spec["label"],
        "canonical_unit": spec["canonical_unit"], "found": False, "verified": False,
        "value": None, "value_as_printed": None, "unit": None, "fiscal_year": None,
        "basis": None, "pdf_page": None, "printed_page": None, "report_title": None,
        "quote": "", "note": "", "reason": "",
    }
    if not chunks:
        row["reason"] = "no candidate pages"
        return row

    user = (f"SOURCES\n-------\n{build_context(chunks, max_total_chars=7000, max_chunk_chars=1600)}\n\n"
            f"COMPANY: {company}\nMETRIC: {spec['label']}\nDEFINITION: {spec['hint']}\n"
            f"EXPECTED UNIT: {spec['canonical_unit']} (report whatever unit is actually printed)")
    try:
        d, provider = llm.structured(SYSTEM, user, MetricExtraction, max_tokens=2000)
    except Exception as e:  # noqa: BLE001
        row["reason"] = f"LLM failure: {type(e).__name__}: {str(e)[:160]}"
        return row
    row["provider"] = provider

    if not d.found:
        row["reason"] = str(d.reason or "model reported not present")[:200]
        return row

    by_id = {f"S{i}": c for i, c in enumerate(chunks, 1)}
    chunk = by_id.get(d.source_id)
    if chunk is None:
        row.update(found=True, reason=f"unknown source id {d.source_id!r}")
        return row

    # V1 quote, V2 digits-on-page, V3 unit, V4 magnitude
    ok_q, why_q = verify_quote(d.quote, chunk["text"])
    ok_n = number_in_chunk(d.value_as_printed, chunk["text"])
    val, canon, note = normalise(d.value_as_printed, d.unit, spec["canonical_unit"])
    lo, hi = spec["plausible"]
    ok_mag = val is not None and canon == spec["canonical_unit"] and lo <= val <= hi
    why_mag = "" if ok_mag else (
        f"value {val} {canon} outside plausible {lo:g}-{hi:g} {spec['canonical_unit']}"
        if val is not None else "unparseable"
    )

    why_reg = unit_contradicts_register(company, d.unit, spec["canonical_unit"])

    reasons = []
    if why_reg:
        reasons.append(why_reg)
    if not ok_q:
        reasons.append(f"quote unverified ({why_q})")
    if not ok_n:
        reasons.append("number not on cited page")
    if not ok_mag:
        reasons.append(why_mag)

    row.update(
        found=True,
        value=val,
        value_as_printed=d.value_as_printed,
        unit=d.unit,
        fiscal_year=d.fiscal_year,
        basis=d.basis,
        pdf_page=chunk["pdf_page"],
        printed_page=chunk.get("printed_page"),
        report_title=chunk["report_title"],
        quote=d.quote,
        canonical_unit=canon,
        note=note,
        verified=bool(ok_q and ok_n and ok_mag and not why_reg),
        reason="; ".join(reasons),
    )
    return row


def main() -> None:
    only = sys.argv[1:] or list(METRICS)
    r = Retriever()
    rows = []
    for metric in only:
        for company in COMPANIES:
            row = extract_one(company, metric, r)
            flag = "OK " if row["verified"] else ("?? " if row["found"] else "-- ")
            print(f"{flag}{company:14s} {metric:16s} {row['value_as_printed']!s:>14s} "
                  f"{str(row['unit'])!s:14s} p.{row['pdf_page']}  {row['reason'][:60]}", flush=True)
            rows.append(row)

    METRICS_RAW.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    cols = ["company", "metric", "metric_label", "value", "canonical_unit", "value_as_printed",
            "unit", "fiscal_year", "basis", "report_title", "pdf_page", "printed_page",
            "verified", "found", "note", "reason", "quote"]
    with open(METRICS_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    n_ok = sum(r_["verified"] for r_ in rows)
    print(f"\n[metrics] {n_ok}/{len(rows)} verified -> {METRICS_CSV}")


if __name__ == "__main__":
    main()
