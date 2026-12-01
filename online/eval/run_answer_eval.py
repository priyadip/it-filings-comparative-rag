"""Online evaluation: grounding, citation accuracy and refusals.

This is the expensive half — one LLM call per question — so it is separate from
the offline retrieval ablation, which needs no API and can be re-run freely.
Budget: ~21 x 7.4k = ~155,000 tokens, about 78% of a 200,000 token/day free
allowance, so roughly one run per day on a free tier.

For answerable questions it records whether the system answered, whether its
verified citations land on a gold page, and whether the expected figures appear.
For unanswerable questions it records whether the system refused.

An API failure is NOT a refusal. Questions whose guard is `LLM-error` are
marked `errored`, excluded from the scores and named in a warning above the
table. An earlier run without that distinction scored four rate-limited
questions as honest abstentions and had to be discarded.

Usage:  python online/eval/run_answer_eval.py
        RAG_LLM_ORDER=local python online/eval/run_answer_eval.py   # no network
        RAG_LLM_ORDER= python online/eval/run_answer_eval.py        # fallback only
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from online.answer import answer_question
from online.client import describe_providers
from offline.retriever import Retriever

HERE = Path(__file__).resolve().parent
GOLD = HERE.parent.parent / "offline" / "eval" / "gold_questions.json"
RESULTS = HERE / "RESULTS.md"


def load_gold() -> dict:
    return json.loads(GOLD.read_text())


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
def write_results(ans) -> None:
    L = ["# Online evaluation — grounding, citations and refusals", "",
         f"_Generated {time.strftime('%Y-%m-%d %H:%M')}; regenerate with "
         "`python online/eval/run_answer_eval.py`._", "",
         "Retrieval is measured separately in "
         "[`offline/eval/RESULTS.md`](../../offline/eval/RESULTS.md).", ""]
    if False:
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
    print(describe_providers(), "\n")
    gold = load_gold()
    ans = eval_answers(gold)
    (HERE / "results.json").write_text(
        json.dumps({"answers": ans}, indent=2, ensure_ascii=False))
    write_results(ans)


if __name__ == "__main__":
    main()
