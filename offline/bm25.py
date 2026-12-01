"""Okapi BM25, implemented from scratch (no rank_bm25 / Lucene / Elasticsearch).

Annual-report specific tokenizer choices:
  * "4,763.8" -> "4763.8"  (Indian/Western digit grouping removed) so a query
    typed as "4763.8" still matches the printed "4,763.8".
  * "11.3%" yields both "11.3" and "11.3%" so either spelling retrieves.
  * light suffix folding ("margins" -> "margin") without a full stemmer, which
    keeps finance terms like "EBIT" and "attrition" intact.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):          # allow `python offline/ingest.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import math
import re
from collections import Counter, defaultdict

TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d[\d,]*\.?\d*%?")
STOP = set(
    """a an the of and or to in for on at by is are was were be been being as that this these those
    with from it its our we their they he she you i not no than then so such which who whom whose
    have has had do does did will would shall should may might can could about into over under
    during per also any all more most other some only own same each both"""
    .split()
)


def _fold(tok: str) -> str:
    if len(tok) > 4:
        for suf in ("ies", "es", "s"):
            if tok.endswith(suf) and len(tok) - len(suf) >= 3:
                return tok[: -len(suf)] + ("y" if suf == "ies" else "")
    return tok


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for m in TOKEN_RE.finditer(text.lower()):
        t = m.group(0)
        if t[0].isdigit():
            pct = t.endswith("%")
            core = t.rstrip("%").replace(",", "")
            if core:
                out.append(core)
                if pct:
                    out.append(core + "%")
        else:
            if t in STOP or len(t) < 2:
                continue
            out.append(_fold(t))
    return out


class BM25:
    """k1/b are the standard Okapi defaults; b is slightly lowered because
    table chunks are short and should not be over-rewarded for brevity."""

    def __init__(self, docs: list[str], k1: float | None = None, b: float | None = None):
        from offline.settings import BM25_B, BM25_K1
        self.k1 = BM25_K1 if k1 is None else k1
        self.b = BM25_B if b is None else b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len: list[int] = []
        for i, d in enumerate(docs):
            tf = Counter(tokenize(d))
            self.doc_len.append(sum(tf.values()))
            for term, f in tf.items():
                self.postings[term].append((i, f))
        self.N = len(docs)
        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 0.0
        self.idf = {
            t: math.log(1.0 + (self.N - len(p) + 0.5) / (len(p) + 0.5))
            for t, p in self.postings.items()
        }

    def search(self, query: str, top_k: int = 60, allowed: set[int] | None = None):
        scores: dict[int, float] = defaultdict(float)
        for term in tokenize(query):
            post = self.postings.get(term)
            if not post:
                continue
            idf = self.idf[term]
            for i, f in post:
                if allowed is not None and i not in allowed:
                    continue
                dl = self.doc_len[i] or 1
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                scores[i] += idf * (f * (self.k1 + 1)) / denom
        return sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]
