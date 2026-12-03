# REPORT

**1. Approach.** Five FY2026 annual reports (2,351 pages) are extracted twice per page —
layout markdown that preserves tables, plus plain text as a coverage check — then chunked
so no table is split and every table carries its heading and the page's unit declarations.
Indexing uses a from-scratch BM25 plus a local dense model. Per company, a focused query is
expanded over annual-report vocabulary; BM25 and dense lists are RRF-fused; the union of
each retriever's top-K is cross-encoder reranked; a per-company quota guarantees every
compared company appears. Answers are Pydantic-validated, and every quote and number is
verified against its cited page.

**2. Tools, models, libraries.** PyMuPDF/pymupdf4llm 2.2 (layout, tables); bge-m3 and
Qwen3-Embedding-0.6B (dense); bge-reranker-v2-m3 (cross-encoder); Instructor + Pydantic;
Groq `gpt-oss-120b` with Gemini 3 Flash failover; numpy, pandas, Plotly, Streamlit. No
vector database: 12,421 normalised vectors are one 49 MB `.npy`, scanned exhaustively in
3.4 ms.

**3. Constraints.** Groq's free tier enforces 8,000 tokens/minute *and* 200,000/day; both
were exhausted mid-evaluation, forcing a context budget and a no-LLM extractive fallback.
Single GPU; 18 minutes to extract all five PDFs.

**4. Assumptions.** All five report FY2026 under Ind AS and are machine-readable (no OCR was
needed). Consolidated figures are preferred over standalone. The PDF page number is the
citation of record.

**5. Top five design decisions.** (i) Tables are never split, and page unit declarations are
attached to them. (ii) Retrieval is entirely local, so an exhausted quota cannot break it.
(iii) Shortlist from each retriever's own top-K, not the fused ranking. (iv) Refuse by
company and by intent, because calibration proved a relevance threshold cannot separate
"TCS revenue" (+4.08) from answerable questions. (v) Five independent checks on every
charted number.

**6. AI-assistant support.** An AI coding assistant was used for most of the code and
documentation. It was verified by measurement rather than by reading: every design claim
here is backed by a number in `eval/RESULTS.md`, and its errors — a sigmoid mistaken for
logits, a unit guessed as crore instead of million, a retry backoff that turned HTTP 429s
into fake refusals — were caught by probes and audits, not by inspection.

**7. Prior work.** Okapi BM25 (Robertson / Spärck Jones); Reciprocal Rank Fusion (Cormack et
al.); the retrieve-then-rerank cascade; BAAI's BGE embedding and reranker models; the
Instructor library. No project was copied.

**8. Failed attempts.** 21 are recorded with their measurements in
[`notes/FAILED_ATTEMPTS.md`](notes/FAILED_ATTEMPTS.md) — including `pypdf` dissolving every
financial table, RRF burying the one page that answered the question, and an entire
evaluation run discarded because rate-limit errors had been scored as honest refusals.
