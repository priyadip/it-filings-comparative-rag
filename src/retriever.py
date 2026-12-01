"""Stage 4 - hybrid retrieval: BM25 + dense, RRF-fused, cross-encoder reranked,
with per-company branches so comparison questions cannot be starved.

Pipeline for one question
-------------------------
1. Company routing      - names/aliases in the question select the companies.
                          No name => all companies are in play.
2. One branch per company (comparison questions get a guaranteed quota each).
   Inside a branch:
     a. BM25 over that company's chunks        -> ranked list
     b. dense cosine over the same chunks      -> ranked list
     c. Reciprocal Rank Fusion of (a) and (b)  -> rank-based, scale-free
3. Cross-encoder rerank of all pooled candidates (bge-reranker-v2-m3).
4. Final selection honours the per-company quota, so a three-way comparison
   always carries evidence from all three reports.

The maximum cross-encoder logit is kept and returned: it is the abstention
signal used by the answerer ("not found in the reports").
"""
from __future__ import annotations
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (CAND_PER_BRANCH, CHUNKS_JSONL, COMPANIES, COMPANY_ALIASES,  # noqa: E402
                    CONTEXT_TOP, EMB_NPY, EMBED_MODEL, RERANK_TOP, RRF_K)
import embedder  # noqa: E402
from bm25 import BM25  # noqa: E402


def detect_companies(question: str) -> list[str]:
    q = " " + re.sub(r"[^a-z0-9&' ]+", " ", question.lower()) + " "
    hits = []
    for company, aliases in COMPANY_ALIASES.items():
        for a in sorted(aliases, key=len, reverse=True):
            if re.search(rf"(?<![a-z]){re.escape(a)}(?![a-z])", q):
                hits.append(company)
                break
    return hits


class Retriever:
    def __init__(self, embed_model: str = EMBED_MODEL, use_dense: bool = True,
                 use_bm25: bool = True, verbose: bool = True):
        self.chunks = [json.loads(l) for l in open(CHUNKS_JSONL)]
        self.embed_model = embed_model
        self.use_dense, self.use_bm25 = use_dense, use_bm25
        self.by_company: dict[str, set[int]] = defaultdict(set)
        for i, c in enumerate(self.chunks):
            self.by_company[c["company"]].add(i)

        self.bm25 = BM25([c["embed_text"] for c in self.chunks]) if use_bm25 else None
        if use_dense:
            path = Path(str(EMB_NPY).format(model=embed_model))
            if not path.exists():
                raise FileNotFoundError(f"missing dense index {path}; run src/index_build.py")
            self.emb = np.load(path)
            if len(self.emb) != len(self.chunks):
                raise ValueError(f"index/chunks mismatch: {len(self.emb)} vs {len(self.chunks)}")
        else:
            self.emb = None
        if verbose:
            print(f"[retriever] {len(self.chunks)} chunks | dense={use_dense} bm25={use_bm25} "
                  f"| model={embed_model}")

    # ---------------------------------------------------------------- branches
    def _dense_rank(self, qvec: np.ndarray, allowed: list[int], k: int):
        sub = self.emb[allowed]
        sims = sub @ qvec
        k = min(k, len(allowed))
        top = np.argpartition(-sims, k - 1)[:k] if k < len(allowed) else np.arange(len(allowed))
        top = top[np.argsort(-sims[top])]
        return [(allowed[j], float(sims[j])) for j in top]

    def _branch(self, query: str, qvec, company: str | None, k: int):
        allowed_set = self.by_company.get(company, set()) if company else set(range(len(self.chunks)))
        allowed = sorted(allowed_set)
        if not allowed:
            return [], {}
        ranks: list[list[int]] = []
        detail: dict[int, dict] = {}
        if self.bm25 is not None:
            bm = self.bm25.search(query, top_k=k, allowed=allowed_set)
            ranks.append([i for i, _ in bm])
            for r, (i, s) in enumerate(bm):
                detail.setdefault(i, {})["bm25"] = s
                detail[i]["bm25_rank"] = r + 1
        if self.emb is not None:
            dn = self._dense_rank(qvec, allowed, k)
            ranks.append([i for i, _ in dn])
            for r, (i, s) in enumerate(dn):
                detail.setdefault(i, {})["dense"] = s
                detail[i]["dense_rank"] = r + 1
        fused: dict[int, float] = defaultdict(float)
        for lst in ranks:
            for r, i in enumerate(lst):
                fused[i] += 1.0 / (RRF_K + r + 1)
        for i, s in fused.items():
            detail[i]["rrf"] = s
        order = sorted(fused.items(), key=lambda kv: -kv[1])
        return order, detail

    # ------------------------------------------------------------------ search
    def search(self, question: str, top_k: int = CONTEXT_TOP, companies: list[str] | None = None,
               do_rerank: bool = True, cand_per_branch: int = CAND_PER_BRANCH):
        targets = companies if companies is not None else detect_companies(question)
        targets = [c for c in targets if c in self.by_company]
        branches: list[str | None] = targets if targets else [None]
        multi = len(branches) > 1

        qvec = None
        if self.emb is not None:
            qvec = embedder.encode(self.embed_model, [question], is_query=True)[0]

        pooled: dict[int, dict] = {}
        for comp in branches:
            query = f"{comp} {question}" if comp and comp.lower() not in question.lower() else question
            order, detail = self._branch(query, qvec, comp, cand_per_branch)
            for i, s in order[:cand_per_branch]:
                if i not in pooled or s > pooled[i].get("rrf", 0):
                    pooled[i] = {**detail.get(i, {}), "rrf": s, "branch": comp}

        cands = sorted(pooled.items(), key=lambda kv: -kv[1]["rrf"])
        if not cands:
            return [], {"max_rerank": float("-inf"), "targets": targets, "n_cands": 0}

        head = cands[:RERANK_TOP] if do_rerank else cands[:top_k]
        if do_rerank:
            scores = embedder.rerank(question, [self.chunks[i]["text"][:4000] for i, _ in head])
            for (i, meta), sc in zip(head, scores):
                meta["rerank"] = float(sc)
            head = sorted(head, key=lambda kv: -kv[1]["rerank"])
        else:
            for i, meta in head:
                meta["rerank"] = meta["rrf"]

        # per-company quota so every compared company is represented
        picked: list[tuple[int, dict]] = []
        if multi:
            quota = max(1, math.ceil(top_k / len(branches)))
            per: dict[str, int] = defaultdict(int)
            for i, meta in head:
                c = self.chunks[i]["company"]
                if per[c] < quota:
                    picked.append((i, meta))
                    per[c] += 1
                if len(picked) >= top_k:
                    break
            chosen = {i for i, _ in picked}
            for i, meta in head:                       # top-up if a company was thin
                if len(picked) >= top_k:
                    break
                if i not in chosen:
                    picked.append((i, meta))
                    chosen.add(i)
        else:
            picked = head[:top_k]

        results = []
        for i, meta in picked[:top_k]:
            c = dict(self.chunks[i])
            c["scores"] = {k: round(v, 4) for k, v in meta.items() if isinstance(v, (int, float))}
            results.append(c)
        diag = {
            "max_rerank": max((m.get("rerank", float("-inf")) for _, m in head), default=float("-inf")),
            "targets": targets,
            "n_cands": len(cands),
            "branches": [b for b in branches],
        }
        return results, diag


def citation_of(chunk: dict) -> str:
    pp = f", printed p.{chunk['printed_page']}" if chunk.get("printed_page") else ""
    return f"[{chunk['company']} | {chunk['report_title']} | PDF p.{chunk['pdf_page']}{pp}]"


if __name__ == "__main__":
    r = Retriever()
    q = " ".join(sys.argv[1:]) or "Compare attrition rate of Infosys, Wipro and HCLTech"
    res, diag = r.search(q)
    print(f"\nQ: {q}\ndiag={diag}\n")
    for c in res:
        print(f"{citation_of(c)}  kind={c['kind']}  scores={c['scores']}")
        print("   " + c["text"][:220].replace("\n", " ") + "\n")
