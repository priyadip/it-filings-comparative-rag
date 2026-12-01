"""Evaluation harness.

Two things are measured, because the brief scores both:

A) RETRIEVAL ABLATION  - recall@k / MRR of the gold page, for
      bm25-only | dense-only | hybrid(RRF) | hybrid+cross-encoder rerank
   and for each embedding model that has an index on disk. This is the
   evidence behind the retriever design decision, not a guess.

B) END-TO-END BEHAVIOUR - for answerable questions: did the system answer, is
   the expected figure present, and do the verified citations land on a gold
   page (citation precision). For unanswerable questions: did it refuse.

Usage:
  python eval/run_eval.py                 # full run, writes eval/RESULTS.md
  python eval/run_eval.py --retrieval     # ablation only (no LLM calls)
  python eval/run_eval.py --answers       # end-to-end only
"""
from __future__ import annotations
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from config import EMB_NPY, EMBED_MODELS  # noqa: E402
from answer import answer_question  # noqa: E402
from retriever import Retriever  # noqa: E402

GOLD = Path(__file__).parent / "gold_questions.json"
RESULTS = Path(__file__).parent / "RESULTS.md"
KS = (1, 3, 5, 8, 20)


def load_gold() -> dict:
    return json.loads(GOLD.read_text())


# --------------------------------------------------------------------- A) retrieval
def gold_page_set(q: dict) -> set[tuple[str, int]]:
    out = set()
    for company, pages in (q.get("gold_pages") or {}).items():
        for p in pages:
            out.add((company, int(p)))
    return out


def eval_retrieval(gold: dict) -> list[dict]:
    configs = []
    for model in EMBED_MODELS:
        if Path(str(EMB_NPY).format(model=model)).exists():
            configs += [
                {"name": f"dense-only [{model}]", "model": model, "bm25": False, "dense": True, "rr": False},
                {"name": f"hybrid RRF [{model}]", "model": model, "bm25": True, "dense": True, "rr": False},
                {"name": f"hybrid+rerank [{model}]", "model": model, "bm25": True, "dense": True, "rr": True},
            ]
    first = next(iter(EMBED_MODELS))
    configs.insert(0, {"name": "bm25-only", "model": first, "bm25": True, "dense": False, "rr": False})

    qs = [q for q in gold["answerable"] if q.get("gold_pages")]
    rows = []
    for cfg in configs:
        try:
            r = Retriever(embed_model=cfg["model"], use_dense=cfg["dense"],
                          use_bm25=cfg["bm25"], verbose=False)
        except FileNotFoundError as e:
            print(f"  skip {cfg['name']}: {e}")
            continue
        hits = {k: 0 for k in KS}
        rr_sum, t0 = 0.0, time.time()
        for q in qs:
            gp = gold_page_set(q)
            res, _ = r.search(q["question"], top_k=max(KS), do_rerank=cfg["rr"])
            ranked = [(c["company"], c["pdf_page"]) for c in res]
            first_hit = next((i + 1 for i, x in enumerate(ranked) if x in gp), None)
            for k in KS:
                if first_hit and first_hit <= k:
                    hits[k] += 1
            rr_sum += (1.0 / first_hit) if first_hit else 0.0
        n = len(qs)
        row = {"config": cfg["name"], "n": n, "MRR": round(rr_sum / n, 3),
               "secs/q": round((time.time() - t0) / n, 2)}
        row.update({f"recall@{k}": round(hits[k] / n, 3) for k in KS})
        rows.append(row)
        print(f"  {row['config']:28s} " + "  ".join(f"r@{k}={hits[k]/n:.2f}" for k in KS)
              + f"  MRR={row['MRR']:.3f}  {row['secs/q']:.2f}s/q", flush=True)
    return rows


# ----------------------------------------------------------------- B) end-to-end
def norm_num(s: str) -> str:
    return re.sub(r"[,\s]", "", str(s)).lower()


def eval_answers(gold: dict) -> dict:
    r = Retriever(verbose=False)
    ans_rows, ref_rows = [], []

    for q in gold["answerable"]:
        res = answer_question(q["question"], r)
        gp = gold_page_set(q)
        cited = [(c["company"], c["pdf_page"]) for c in res["citations"]]
        on_gold = [c for c in cited if c in gp] if gp else cited
        expects = q.get("expect_contains") or []
        hay = norm_num(res["answer"] + " " + json.dumps(res.get("per_company", [])))
        got = [e for e in expects if norm_num(e) in hay]
        guard = res["diagnostics"]["guard"]
        ans_rows.append({
            "id": q["id"], "question": q["question"], "answered": not res["not_found"],
            # An LLM/transport failure is NOT a refusal. Scoring it as one
            # silently corrupted an earlier run: rate-limited questions were
            # recorded as honest abstentions, indistinguishable from the real
            # thing. Errors are excluded from the scores and reported separately.
            "errored": guard == "LLM-error",
            "guard": res["diagnostics"]["guard"], "provider": res["diagnostics"]["provider"],
            "n_citations": len(res["citations"]),
            "n_rejected": len(res.get("rejected_citations") or []),
            "citation_precision": round(len(on_gold) / len(cited), 2) if cited else 0.0,
            "expect_hit": f"{len(got)}/{len(expects)}" if expects else "-",
            "answer": res["answer"][:400], "caveats": res.get("caveats", []),
            "citations": [c["citation"] for c in res["citations"]],
        })
        tag = "ERROR  " if ans_rows[-1]["errored"] else ("yes    " if not res["not_found"] else "refused")
        print(f"  [{q['id']:4s}] {tag} cites={len(res['citations'])} "
              f"prec={ans_rows[-1]['citation_precision']} expect={ans_rows[-1]['expect_hit']} "
              f"guard={guard}", flush=True)

    for q in gold["unanswerable"]:
        res = answer_question(q["question"], r)
        guard = res["diagnostics"]["guard"]
        ref_rows.append({
            "id": q["id"], "question": q["question"], "refused": res["not_found"],
            "errored": guard == "LLM-error",
            "guard": res["diagnostics"]["guard"], "provider": res["diagnostics"]["provider"],
            "max_rerank": round(res["diagnostics"].get("max_rerank", 0.0), 2),
            "answer": res["answer"][:300], "why": q.get("why", ""),
        })
        tag = "ERROR" if ref_rows[-1]["errored"] else ("refused" if res["not_found"] else "ANSWERED")
        print(f"  [{q['id']:4s}] {tag} guard={guard}", flush=True)

    return {"answerable": ans_rows, "unanswerable": ref_rows}


# ------------------------------------------------------------------------ report
def write_results(retr_rows, ans) -> None:
    L = ["# Evaluation results", "",
         f"_Generated {time.strftime('%Y-%m-%d %H:%M')} — regenerate with `python eval/run_eval.py`._", ""]
    if retr_rows:
        L += ["## A. Retrieval ablation (gold page in top-k)", "",
              "| config | n | " + " | ".join(f"recall@{k}" for k in KS) + " | MRR | s/query |",
              "|---|---|" + "---|" * (len(KS) + 2)]
        for r_ in retr_rows:
            L.append(f"| {r_['config']} | {r_['n']} | "
                     + " | ".join(f"{r_[f'recall@{k}']:.3f}" for k in KS)
                     + f" | {r_['MRR']:.3f} | {r_['secs/q']:.2f} |")
        L.append("")
    if ans:
        a, u = ans["answerable"], ans["unanswerable"]
        err = [x for x in a + u if x.get("errored")]
        a_ok = [x for x in a if not x.get("errored")]
        u_ok = [x for x in u if not x.get("errored")]
        n_ans = sum(x["answered"] for x in a_ok)
        prec = sum(x["citation_precision"] for x in a_ok) / len(a_ok) if a_ok else 0
        n_ref = sum(x["refused"] for x in u_ok)
        warn = ([f"> **{len(err)} question(s) failed with an API error, not a refusal** "
                 f"({', '.join(x['id'] for x in err)}), and are excluded from the scores "
                 "below. An API failure is not model behaviour and must not be reported "
                 "as one.", ""] if err else [])
        L += ["## B. End-to-end behaviour", ""] + warn + [
              f"- Answerable questions answered: **{n_ans}/{len(a_ok)}**",
              f"- Mean citation precision (verified citation lands on a gold page): **{prec:.2f}**",
              f"- Unanswerable questions correctly refused: **{n_ref}/{len(u_ok)}**", "",
              "### Answerable", "",
              "| id | question | answered | citations | rejected | cite precision | expected figures | guard |",
              "|---|---|---|---|---|---|---|---|"]
        for x in a:
            L.append(f"| {x['id']} | {x['question']} | {'yes' if x['answered'] else 'NO'} | "
                     f"{x['n_citations']} | {x['n_rejected']} | {x['citation_precision']:.2f} | "
                     f"{x['expect_hit']} | {x['guard']} |")
        L += ["", "### Unanswerable (must refuse)", "",
              "| id | question | refused | guard | best rerank score |", "|---|---|---|---|---|"]
        for x in u:
            L.append(f"| {x['id']} | {x['question']} | {'yes' if x['refused'] else 'NO'} | "
                     f"{x['guard']} | {x['max_rerank']} |")
        L += ["", "### Transcript", ""]
        for x in a + u:
            L += [f"**[{x['id']}] {x['question']}**", "", f"> {x['answer']}", ""]
            for c in x.get("citations", []):
                L.append(f"- `{c}`")
            if x.get("caveats"):
                L += [f"- caveat: {c}" for c in x["caveats"]]
            L.append("")
    RESULTS.write_text("\n".join(L))
    print(f"\n[eval] wrote {RESULTS}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", action="store_true")
    ap.add_argument("--answers", action="store_true")
    a = ap.parse_args()
    do_r = a.retrieval or not (a.retrieval or a.answers)
    do_a = a.answers or not (a.retrieval or a.answers)
    gold = load_gold()
    retr = eval_retrieval(gold) if do_r else []
    ans = eval_answers(gold) if do_a else None
    out = {"retrieval": retr, "answers": ans}
    (Path(__file__).parent / "results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    write_results(retr, ans)


if __name__ == "__main__":
    main()
