"""Citation-audit CLI: look up or search any page of any report.

A judge (or we) can verify a citation in one command instead of opening a
400-page PDF:

  python src/page_tool.py show Infosys 193          # print that page's text
  python src/page_tool.py grep "attrition rate"     # which pages mention it
  python src/page_tool.py grep "4,763.8" --company LTIMindtree
  python src/page_tool.py num 423076                # digit-insensitive number hunt
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):          # allow `python offline/ingest.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse
import json
import re
import sys
from pathlib import Path

from offline.settings import PAGES_JSONL


def load():
    return [json.loads(l) for l in open(PAGES_JSONL)]


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("show"); s1.add_argument("company"); s1.add_argument("page", type=int)
    s1.add_argument("--raw", action="store_true", help="raw text view instead of markdown")
    s2 = sub.add_parser("grep"); s2.add_argument("pattern"); s2.add_argument("--company", default=None)
    s2.add_argument("--context", type=int, default=110)
    s3 = sub.add_parser("num"); s3.add_argument("number"); s3.add_argument("--company", default=None)
    a = ap.parse_args()
    pages = load()

    if a.cmd == "show":
        for p in pages:
            if p["company"].lower().startswith(a.company.lower()) and p["pdf_page"] == a.page:
                pp = f" (printed p.{p['printed_page']})" if p["printed_page"] else ""
                print(f"=== {p['company']} | {p['report_title']} | PDF p.{p['pdf_page']}{pp} "
                      f"| tables={p['n_tables']} coverage={p['md_coverage']} ===\n")
                print(p["text_raw"] if a.raw else p["text_md"])
                return
        print("page not found")

    elif a.cmd == "grep":
        rx = re.compile(a.pattern, re.I)
        n = 0
        for p in pages:
            if a.company and not p["company"].lower().startswith(a.company.lower()):
                continue
            for m in rx.finditer(p["text_md"]):
                s = max(0, m.start() - a.context // 2)
                snip = p["text_md"][s: m.end() + a.context // 2].replace("\n", " ")
                print(f"{p['company']:14s} p.{p['pdf_page']:<4d} …{snip}…")
                n += 1
                break
        print(f"\n{n} page(s) matched")

    elif a.cmd == "num":
        target = re.sub(r"[,\s]", "", a.number)
        n = 0
        for p in pages:
            if a.company and not p["company"].lower().startswith(a.company.lower()):
                continue
            flat = re.sub(r"[,\s ]", "", p["text_md"])
            if target in flat:
                i = flat.index(target)
                print(f"{p['company']:14s} p.{p['pdf_page']:<4d} …{flat[max(0,i-60):i+80]}…")
                n += 1
        print(f"\n{n} page(s) contain {a.number}")


if __name__ == "__main__":
    main()
