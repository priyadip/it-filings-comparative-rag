"""Offline evaluation: does retrieval put the right page in front of the model?

No LLM is called, so this can be re-run freely — unlike the online evaluation,
which costs ~78% of a day's free token allowance.

Measures recall@k and MRR of the gold page for every retrieval configuration
that has an index on disk:

    bm25-only | dense-only | hybrid (RRF) | hybrid + cross-encoder rerank

across every embedding model in `config/retrieval.yaml`. This is the evidence
behind the retriever design, not a guess — and twice it contradicted a choice
already made, which is recorded in the README rather than quietly dropped.

Usage:  python offline/eval/run_retrieval_eval.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from offline.retriever import Retriever
from offline.settings import EMBED_MODELS, emb_path

HERE = Path(__file__).resolve().parent
GOLD = HERE / "gold_questions.json"
RESULTS_MD = HERE / "RESULTS.md"
RESULTS_JSON = HERE / "results.json"
KS = (1, 3, 5, 8, 20)


def load_gold() -> dict:
    return json.loads(GOLD.read_text())


def gold_page_set(q: dict) -> set[tuple[str, int]]:
    return {(company, int(p))
            for company, pages in (q.get("gold_pages") or {}).items()
            for p in pages}


def configs() -> list[dict]:
    out = []
    first = next(iter(EMBED_MODELS))
    out.append({"name": "bm25-only", "model": first, "bm25": True, "dense": False, "rr": False})
    for model in EMBED_MODELS:
        if emb_path(model).exists():
            out += [
                {"name": f"dense-only [{model}]", "model": model, "bm25": False, "dense": True, "rr": False},
                {"name": f"hybrid RRF [{model}]", "model": model, "bm25": True, "dense": True, "rr": False},
                {"name": f"hybrid+rerank [{model}]", "model": model, "bm25": True, "dense": True, "rr": True},
            ]
    return out


def run(gold: dict) -> list[dict]:
    questions = [q for q in gold["answerable"] if q.get("gold_pages")]
    rows = []
    for cfg in configs():
        try:
            r = Retriever(embed_model=cfg["model"], use_dense=cfg["dense"],
                          use_bm25=cfg["bm25"], verbose=False)
        except FileNotFoundError as e:
            print(f"  skip {cfg['name']}: {e}")
            continue
        hits = {k: 0 for k in KS}
        rr_sum, t0 = 0.0, time.time()
        for q in questions:
            gp = gold_page_set(q)
            res, _ = r.search(q["question"], top_k=max(KS), do_rerank=cfg["rr"])
            ranked = [(c["company"], c["pdf_page"]) for c in res]
            first_hit = next((i + 1 for i, x in enumerate(ranked) if x in gp), None)
            for k in KS:
                if first_hit and first_hit <= k:
                    hits[k] += 1
            rr_sum += (1.0 / first_hit) if first_hit else 0.0
        n = len(questions)
        row = {"config": cfg["name"], "n": n, "MRR": round(rr_sum / n, 3),
               "secs/q": round((time.time() - t0) / n, 2)}
        row.update({f"recall@{k}": round(hits[k] / n, 3) for k in KS})
        rows.append(row)
        print(f"  {row['config']:28s} "
              + "  ".join(f"r@{k}={hits[k]/n:.2f}" for k in KS)
              + f"  MRR={row['MRR']:.3f}  {row['secs/q']:.2f}s/q", flush=True)
    return rows


def write(rows: list[dict]) -> None:
    L = ["# Offline evaluation — retrieval", "",
         f"_Generated {time.strftime('%Y-%m-%d %H:%M')}; regenerate with "
         "`python offline/eval/run_retrieval_eval.py`. No LLM is called._", "",
         "Gold page in top-k. Gold pages are derived mechanically by "
         "`build_gold_pages.py`, which records **every** page carrying the defining "
         "figure: a headline figure is typically printed on many pages of a report "
         "(MD&A, financial highlights, the statement itself, the segment note) and "
         "retrieving any of them is correct.", "",
         "| config | n | " + " | ".join(f"recall@{k}" for k in KS) + " | MRR | s/query |",
         "|---|---|" + "---|" * (len(KS) + 2)]
    for r in rows:
        L.append(f"| {r['config']} | {r['n']} | "
                 + " | ".join(f"{r[f'recall@{k}']:.3f}" for k in KS)
                 + f" | {r['MRR']:.3f} | {r['secs/q']:.2f} |")
    L += ["", "**Caveat:** n is small (one question is worth 0.077 recall), so "
              "differences under about 0.15 are not resolvable here. These numbers "
              "justify the pipeline *shape*; they are too small to crown a model."]
    RESULTS_MD.write_text("\n".join(L) + "\n")
    RESULTS_JSON.write_text(json.dumps(rows, indent=2))
    print(f"\n[eval] wrote {RESULTS_MD}")


if __name__ == "__main__":
    write(run(load_gold()))
