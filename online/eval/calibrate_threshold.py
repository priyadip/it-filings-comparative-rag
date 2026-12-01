"""Calibrate the abstention threshold (G1) from data, not intuition.

Runs retrieval for every gold question and records the best cross-encoder
logit. Answerable questions should sit well above the threshold and
unanswerable ones well below it; the script prints the separation and the
threshold that maximises correct decisions.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
import sys
from pathlib import Path

from offline.retriever import Retriever

GOLD = Path(__file__).resolve().parent.parent.parent / "offline" / "eval" / "gold_questions.json"


def main() -> None:
    gold = json.loads(GOLD.read_text())
    r = Retriever(verbose=False)
    pos, neg = [], []
    print(f"{'id':5s} {'kind':12s} {'best logit':>11s}  question")
    for q in gold["answerable"]:
        _, d = r.search(q["question"], top_k=8, do_rerank=True)
        pos.append((q["id"], d["max_rerank"]))
        print(f"{q['id']:5s} {'answerable':12s} {d['max_rerank']:+11.3f}  {q['question'][:62]}")
    for q in gold["unanswerable"]:
        _, d = r.search(q["question"], top_k=8, do_rerank=True)
        neg.append((q["id"], d["max_rerank"]))
        print(f"{q['id']:5s} {'UNanswerable':12s} {d['max_rerank']:+11.3f}  {q['question'][:62]}")

    pv = sorted(v for _, v in pos)
    nv = sorted(v for _, v in neg)
    print(f"\nanswerable   min={pv[0]:+.3f}  median={pv[len(pv)//2]:+.3f}  max={pv[-1]:+.3f}")
    print(f"unanswerable min={nv[0]:+.3f}  median={nv[len(nv)//2]:+.3f}  max={nv[-1]:+.3f}")
    print(f"margin (lowest answerable - highest unanswerable) = {pv[0] - nv[-1]:+.3f}")

    best, best_t = -1, None
    cands = sorted({round(x, 2) for x in pv + nv} | {-11.0, -9.0, -7.0, -5.0, -3.0, -2.0, 0.0})
    for t in cands:
        correct = sum(v >= t for v in pv) + sum(v < t for v in nv)
        if correct > best:
            best, best_t = correct, t
    print(f"\nbest single threshold: {best_t:+.2f} -> {best}/{len(pv)+len(nv)} correct G1 decisions")
    print("(G1 only needs to catch the clear cases; G2/G3 catch the rest, so prefer a")
    print(" permissive threshold over one tuned to this small set.)")


if __name__ == "__main__":
    main()
