# Offline evaluation — retrieval

_Generated 2026-12-02 01:25; regenerate with `python offline/eval/run_retrieval_eval.py`. No LLM is called._

Gold page in top-k. Gold pages are derived mechanically by `build_gold_pages.py`, which records **every** page carrying the defining figure: a headline figure is typically printed on many pages of a report (MD&A, financial highlights, the statement itself, the segment note) and retrieving any of them is correct.

| config | n | recall@1 | recall@3 | recall@5 | recall@8 | recall@20 | MRR | s/query |
|---|---|---|---|---|---|---|---|---|
| bm25-only | 13 | 0.462 | 0.846 | 0.923 | 0.923 | 0.923 | 0.644 | 0.02 |
| dense-only [bge-m3] | 13 | 0.846 | 0.923 | 0.923 | 1.000 | 1.000 | 0.896 | 1.07 |
| hybrid RRF [bge-m3] | 13 | 0.692 | 0.923 | 0.923 | 1.000 | 1.000 | 0.817 | 0.09 |
| hybrid+rerank [bge-m3] | 13 | 0.846 | 1.000 | 1.000 | 1.000 | 1.000 | 0.923 | 1.35 |
| dense-only [qwen3-0.6b] | 13 | 0.923 | 1.000 | 1.000 | 1.000 | 1.000 | 0.962 | 0.59 |
| hybrid RRF [qwen3-0.6b] | 13 | 0.846 | 0.846 | 1.000 | 1.000 | 1.000 | 0.881 | 0.08 |
| hybrid+rerank [qwen3-0.6b] | 13 | 0.769 | 0.923 | 1.000 | 1.000 | 1.000 | 0.865 | 0.95 |

**Caveat:** n is small (one question is worth 0.077 recall), so differences under about 0.15 are not resolvable here. These numbers justify the pipeline *shape*; they are too small to crown a model.
