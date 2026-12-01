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

import sys
from pathlib import Path

if __package__ in (None, ""):          # allow `python offline/ingest.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import itertools
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from offline import embedder
from offline.bm25 import BM25
from offline.settings import (CAND_PER_BRANCH, CHUNKS_JSONL, COMPANIES,
                              COMPANY_ALIASES, CONTEXT_TOP, EMBED_MODEL,
                              RERANK_PER_BRANCH, RERANK_TOP, RRF_K, emb_path)


# Annual-report vocabulary. Deterministic, no LLM call, no latency: the same
# disclosure is written differently by different companies, and a user types it
# differently again. Each matching rule adds ONE extra query variant, whose
# BM25 and dense lists are fused with the original.
EXPANSIONS: list[tuple[str, str]] = [
    (r"\bfy\s*-?\s*26\b|\bfy\s*-?\s*2026\b|\b2025-26\b",
     "FY2026 FY26 year ended March 31 2026"),
    (r"\battrition\b",
     "attrition rate voluntary attrition LTM attrition employee turnover"),
    (r"\b(headcount|employees|workforce|staff)\b",
     "total employees headcount workforce as at March 31 2026"),
    (r"\brevenue\b",
     "revenue from operations total income consolidated statement of profit and loss"),
    (r"\b(margin|profitability)\b",
     "operating margin EBIT margin EBITDA margin operating profit"),
    (r"\b(geograph|region|america|europe)\w*",
     "revenue by geography geographic segment North America Europe Rest of the World"),
    (r"\b(vertical|industry|segment)\w*",
     "revenue by vertical industry segment business segment information"),
    (r"\b(ai|artificial intelligence|genai|generative)\b",
     "artificial intelligence AI generative AI investments capability"),
    (r"\brisk\w*",
     "principal risks risk management key risks mitigation"),
]


def expand_query(query: str, max_variants: int = 3) -> list[str]:
    """[original, +domain terms, ...] - the original is always first."""
    out = [query]
    extras = [rep for pat, rep in EXPANSIONS if re.search(pat, query, flags=re.I)]
    if extras:
        out.append(query + " " + " ".join(extras[:3]))
    for rep in extras[3:]:
        if len(out) >= max_variants:
            break
        out.append(query + " " + rep)
    return out[:max_variants]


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
            path = emb_path(embed_model)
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

    # Comparative framing is about the QUESTION, not about any company's pages.
    # "Which company reports the highest attrition rate?" run per branch becomes
    # "<Company> which company reports the highest attrition rate", and the
    # meta-wording swamps the metric: measured, that retrieved the attrition
    # figure for 1 of 5 companies even at top_k=20, so the answerer could only
    # have guessed a ranking. Stripping the framing leaves "<Company> reports
    # attrition rate", which is what each branch should actually look for.
    _COMPARATIVE_RE = [
        re.compile(p, re.I) for p in (
            r"\b(which|whichever)\s+(of\s+the\s+)?(\w+\s+)?(company|companies|firm|firms|report|reports|one)\b",
            r"\b(the\s+)?(highest|lowest|best|worst|most|least|largest|smallest|top|bottom)\b",
            r"\b(across|among|between)\s+(the\s+)?(\w+\s+)?(companies|firms|reports)\b",
            r"\b(all|each|every|any)\s+(of\s+the\s+)?(\w+\s+)?(companies|firms|reports)\b",
            r"\bcompare\s+(the\s+)?(\w+\s+)?(companies|firms|reports)\b",
            r"\b(five|three|four)\s+(companies|firms|reports)\b",
        )
    ]

    def _strip_comparative_framing(self, question: str) -> str:
        q = question
        for rx in self._COMPARATIVE_RE:
            q = rx.sub(" ", q)
        q = re.sub(r"\s{2,}", " ", q).strip(" ,;?.")
        return q or question

    def _focus_query(self, question: str, company: str, others: list[str]) -> str:
        """Query for one company's branch, with the OTHER companies' names removed.

        "Compare the FY2026 revenue of Infosys, Wipro and HCLTech" run verbatim
        inside the HCLTech branch spends most of its lexical and semantic weight
        on Infosys and Wipro. Measured effect: the branch returned HCLTech pages
        about EPS and service lines instead of the revenue table, the comparison
        lost two of its three companies, and the answerer correctly - but
        uselessly - refused. Stripping the other names fixes the branch.
        """
        q = question
        for other in others:
            for alias in sorted(COMPANY_ALIASES.get(other, []), key=len, reverse=True):
                q = re.sub(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", " ", q, flags=re.I)
        # tidy the wreckage left by deleting names: ", and .", "of and X", "X and ."
        q = re.sub(r"[,\s]*\b(?:and|&)\b[,\s]*(?=[.?!,]|$)", " ", q, flags=re.I)
        q = re.sub(r"\b(of|across|between|for)\b[,\s]*\b(and|&)\b", r"\1", q, flags=re.I)
        q = re.sub(r"[,\s]{2,}", " ", q)
        q = re.sub(r"\s+([.?!,])", r"\1", q)
        q = re.sub(r"\s{2,}", " ", q).strip(" ,;")
        q = self._strip_comparative_framing(q)
        return f"{company} {q}" if company.lower() not in q.lower() else q

    def _branch(self, variants: list[str], qvecs, company: str | None, k: int):
        """Retrieve for one company using every query variant.

        Each variant contributes its own BM25 and dense ranked list, and all of
        them are fused. This is what makes retrieval robust to the wording of
        the question: the same fact is reachable whether the user types "FY26"
        or "FY2026", "attrition" or "voluntary attrition".
        """
        allowed_set = self.by_company.get(company, set()) if company else set(range(len(self.chunks)))
        allowed = sorted(allowed_set)
        if not allowed:
            return [], {}, []
        ranks: list[list[int]] = []
        detail: dict[int, dict] = {}
        for vi, variant in enumerate(variants):
            if self.bm25 is not None:
                bm = self.bm25.search(variant, top_k=k, allowed=allowed_set)
                ranks.append([i for i, _ in bm])
                for r, (i, s) in enumerate(bm):
                    d = detail.setdefault(i, {})
                    if s > d.get("bm25", float("-inf")):
                        d["bm25"] = s
                        d["bm25_rank"] = r + 1
            if self.emb is not None and qvecs is not None:
                dn = self._dense_rank(qvecs[vi], allowed, k)
                ranks.append([i for i, _ in dn])
                for r, (i, s) in enumerate(dn):
                    d = detail.setdefault(i, {})
                    if s > d.get("dense", float("-inf")):
                        d["dense"] = s
                        d["dense_rank"] = r + 1
        fused: dict[int, float] = defaultdict(float)
        for lst in ranks:
            for r, i in enumerate(lst):
                fused[i] += 1.0 / (RRF_K + r + 1)
        for i, s in fused.items():
            detail[i]["rrf"] = s
        order = sorted(fused.items(), key=lambda kv: -kv[1])
        return order, detail, ranks

    # ------------------------------------------------------------------ search
    def search(self, question: str, top_k: int = CONTEXT_TOP, companies: list[str] | None = None,
               do_rerank: bool = True, cand_per_branch: int = CAND_PER_BRANCH):
        targets = companies if companies is not None else detect_companies(question)
        targets = [c for c in targets if c in self.by_company]
        branches: list[str | None] = targets if targets else [None]
        multi = len(branches) > 1

        # one focused query per branch, then expand each into variants
        branch_variants: list[list[str]] = []
        for comp in branches:
            if comp is None:
                base = question
            elif multi:
                base = self._focus_query(question, comp, [c for c in branches if c and c != comp])
            else:
                stripped = self._strip_comparative_framing(question)
                base = (f"{comp} {stripped}"
                        if comp.lower() not in stripped.lower() else stripped)
            branch_variants.append(expand_query(base))

        # encode every variant of every branch in a single batched call
        qvecs_per_branch: list[object] = [None] * len(branches)
        if self.emb is not None:
            flat = [v for vs in branch_variants for v in vs]
            vecs = embedder.encode(self.embed_model, flat, is_query=True)
            at = 0
            for bi, vs in enumerate(branch_variants):
                qvecs_per_branch[bi] = vecs[at: at + len(vs)]
                at += len(vs)

        pooled: dict[int, dict] = {}
        branch_picks: list[list[int]] = []  # one candidate list per company
        branch_query: dict[int, str] = {}   # which query each candidate is judged against
        for bi, comp in enumerate(branches):
            variants = branch_variants[bi]
            query = variants[0]
            order, detail, ranks = self._branch(variants, qvecs_per_branch[bi], comp, cand_per_branch)
            for i, s in order[:cand_per_branch]:
                if i not in pooled or s > pooled[i].get("rrf", 0):
                    pooled[i] = {**detail.get(i, {}), "rrf": s, "branch": comp}

            # The reranker only judges what it is shown, so recall into the
            # shortlist must not depend on the fused ranking. Wipro's
            # consolidated P&L sits at dense rank 11 and BM25 rank 2,526: RRF
            # put it outside the top 24, yet the cross-encoder scores it -0.13,
            # better than every chunk RRF did shortlist (best -0.42). So take
            # the union of each retriever's own top-K as well as the fused top-K.
            per = max(4, RERANK_PER_BRANCH // (len(ranks) + 1))
            picks: list[int] = []
            for lst in ranks:                       # BM25 top-K, dense top-K
                picks.extend(lst[:per])
            picks.extend(i for i, _ in order[:per])  # fused top-K
            mine: list[int] = []
            for i in picks:
                if i not in branch_query:
                    branch_query[i] = query
                    mine.append(i)
                # A per-retriever pick can sit outside the fused top-N, so it may
                # have no `pooled` entry yet; give it one or the rerank step
                # raises KeyError on it.
                if i not in pooled:
                    d = detail.get(i, {})
                    pooled[i] = {**d, "rrf": d.get("rrf", 0.0), "branch": comp}
            branch_picks.append(mine)

        # Interleave the branches round-robin before applying the global cap,
        # so truncating the shortlist never deletes a whole company.
        shortlist: list[int] = []
        for row in itertools.zip_longest(*branch_picks):
            shortlist.extend(i for i in row if i is not None)

        cands = sorted(pooled.items(), key=lambda kv: -kv[1]["rrf"])
        if not cands:
            return [], {"max_rerank": float("-inf"), "targets": targets, "n_cands": 0}

        if do_rerank:
            # every branch is represented in the pool the cross-encoder judges
            head = [(i, pooled[i]) for i in shortlist[:RERANK_TOP]]
        else:
            head = cands[:top_k]
        if do_rerank:
            # Each candidate is scored against ITS OWN branch query. Judging a
            # Wipro page against "compare Infosys, Wipro and HCLTech" scored
            # every Wipro passage negative (-0.57 .. -2.82) while HCLTech pages
            # scored +3.76, purely because the question names three companies -
            # so the reranker was deciding which company the question was
            # "really" about instead of which page answers it.
            groups: dict[str, list[int]] = {}
            for i, _ in head:
                groups.setdefault(branch_query.get(i, question), []).append(i)
            for gq, idxs in groups.items():
                scores = embedder.rerank(gq, [self.chunks[i]["text"][:4000] for i in idxs])
                for i, sc in zip(idxs, scores):
                    pooled[i]["rerank"] = float(sc)
            head = sorted(head, key=lambda kv: -kv[1].get("rerank", float("-inf")))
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
    q = " ".join(sys.argv[1:]) or (
        "Compare attrition rate of " + ", ".join(COMPANIES[:2]) + " and " + COMPANIES[2]
        if len(COMPANIES) >= 3 else f"attrition rate of {COMPANIES[0]}")
    res, diag = r.search(q)
    print(f"\nQ: {q}\ndiag={diag}\n")
    for c in res:
        print(f"{citation_of(c)}  kind={c['kind']}  scores={c['scores']}")
        print("   " + c["text"][:220].replace("\n", " ") + "\n")
