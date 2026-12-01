# Record of failed attempts and dead ends

Kept deliberately, as the brief asks ("Track every failed attempt"). Each entry
is something that was actually tried and measured on these five PDFs, not a
hypothetical.

## Extraction

1. **`pypdf` / `pdftotext -layout` as the primary extractor — rejected.**
   Both reconstruct prose in correct reading order, but on the financial pages
   the tables collapse: on LTIMindtree PDF p.100 the employee-benefits table
   came out as a bare run of numbers with the row labels detached. A number
   with no label cannot be cited safely, so these were dropped as primary
   (poppler is still useful for eyeballing a page during debugging).

2. **`PyMuPDF get_text(..., sort=True)` — rejected outright.**
   On two-column MD&A pages the sort interleaved the columns, producing text
   like `"Income | The number of active customers, as on March 31, 2026, |
   Break-up of employee benefits expense"` on one line. Strictly worse than
   the unsorted default.

3. **Mis-diagnosis: "pymupdf4llm drops prose".**
   First comparison appeared to show the sentence *"North America grew by 4.0%,
   Europe grew by 12.4%…"* missing from the markdown. It was not missing — the
   layout engine *reorders* blocks (tables are emitted after the surrounding
   prose), and only the first 1,600 characters had been inspected. A direct
   substring probe (`probe in md` → `True`) disproved it, and the character
   coverage ratio was 5,629 vs 5,713 alphanumerics. The lesson was kept as a
   permanent guard: `md_coverage` is computed for every page, and any page
   below 0.80 is additionally indexed from its raw text view.

4. **`mdp["tables"]` — key does not exist.**
   In `pymupdf4llm` 2.2 with `page_chunks=True` the per-page dict keys are
   `metadata / toc_items / page_boxes / text` only, so the table count was
   silently 0 for every page in the first ingest run. Replaced with
   `count_md_tables()`, which counts blocks of consecutive pipe rows in the
   emitted markdown.

5. **Docling as the extractor — not attempted after costing it.**
   Third-party benchmarks score Docling well above pymupdf4llm on table
   fidelity (≈0.89 vs ≈0.40 on one public bench), but it runs layout models
   per page. At the measured pymupdf4llm cost of ~0.46 s/page the five reports
   already take ~18 minutes for 2,351 pages; Docling would have consumed the
   whole first iteration. Recorded as the first thing to try with more time.

## APIs

6. **Groq returned `HTTP 403 error code: 1010` for every chat request.**
   The models endpoint worked and `curl` worked, so it was not the key. Cause:
   Groq sits behind Cloudflare, which rejects the default `Python-urllib/3.11`
   User-Agent. Fixed by sending a generic `User-Agent` header.

7. **`openai/gpt-oss-120b` returned an empty `content`.**
   It is a reasoning model: with `max_tokens: 20` the whole budget went to
   hidden reasoning tokens and `finish_reason` was `length`. Fixed with
   `max_completion_tokens` in the thousands plus `reasoning_effort: "low"`.

8. **Three Gemini models rejected before one worked.**
   `gemini-3.8-flash`, `gemini-3.5-flash` and `gemini-flash-latest` all return
   `HTTP 503 "This model is currently experiencing high demand"` on this key;
   `gemini-2.5-flash` returns `HTTP 404 "no longer available to new users"`.
   Settled on `gemini-3-flash-preview`, and because the 503s are intermittent
   the generator was made a failover chain (Groq primary → Gemini fallback)
   rather than a single provider.

9. **Gemini embeddings as the dense retriever — rejected on reliability.**
   `gemini-embedding-001` works, but given the 503 rate on the sibling chat
   endpoints, putting an API on the query path would make retrieval fail when
   the quota does. Retrieval was moved fully local (bge-m3 + bge-reranker-v2-m3
   on the GPU); the API is only touched for the final generation.

## Earlier pipeline in this repo

10. **`data/extracted_pages.json` (first attempt, superseded).**
    2,338 page records of flat text, no table structure, no page-label or
    coverage metadata, and page text line-wrapped mid-sentence. Kept on disk
    for reference; the pipeline no longer reads it.
