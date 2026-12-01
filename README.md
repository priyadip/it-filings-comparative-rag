# Indian IT companies — annual reports, compared and cited

**HCLTech AI Engineer Hackathon · IIT Gandhinagar · Use Case 2**

A retrieval system over the FY2026 annual reports of **five** NSE-listed Indian IT
companies (the brief asks for three or more). It does two things, and refuses to do a
third:

* **R1** — comparison charts where every bar carries the report page its number came
  from, and where a unit or fiscal-year mismatch is stated on screen rather than
  averaged away.
* **R2** — a question box answered **only** from those five reports, with a
  company/report/page citation and a verified verbatim quote behind every claim.
* **Refusal** — anything the reports do not disclose returns *"not found in the
  reports"*. No guess, no outside knowledge, no investment advice.

Retrieval runs entirely locally (BM25 written from scratch + a dense index + a
cross-encoder reranker on the GPU). An LLM is used only for the final wording of an
answer, and never gets to see anything except retrieved report passages.

---

## 1. Source register

All five are the full integrated annual report, downloaded from the company's own
investor-relations page, not a summary or a press release.

| Company | Report title | FY | File | Pages | Currency as printed | Source | Downloaded |
|---|---|---|---|---|---|---|---|
| HCLTech | HCLTech Integrated Annual Report 2025-26 | FY2026 (to 31-Mar-2026) | `DOCs/hcl_tech-annual-report-2025-26.pdf` | 462 | ₹ crore | [hcltech.com/investors](https://www.hcltech.com/investors/annual-reports) | 2026-12-01 |
| Infosys | Infosys Integrated Annual Report 2025-26 | FY2026 (to 31-Mar-2026) | `DOCs/infosys-ar-26.pdf` | 383 | ₹ crore | [infosys.com/investors](https://www.infosys.com/investors/reports-filings/annual-report.html) | 2026-12-01 |
| LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | FY2026 (to 31-Mar-2026) | `DOCs/ltm-limited-ir-2025-26.pdf` | 275 | ₹ million | [ltimindtree.com/investors](https://www.ltimindtree.com/investors/financial-information/) | 2026-12-01 |
| Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | FY2026 (to 31-Mar-2026) | `DOCs/tech_mahindra-tml-integrated-annual-report-fy-2025-2026.pdf` | 683 | ₹ million | [techmahindra.com/investors](https://www.techmahindra.com/investors/financial-and-annual-reports/) | 2026-12-01 |
| Wipro | Wipro Integrated Annual Report 2025-26 | FY2026 (to 31-Mar-2026) | `DOCs/wipro-Integrated-annual-report-2025-26.pdf` | 548 | ₹ million | [wipro.com/investors](https://www.wipro.com/investors/) | 2026-12-01 |

All five report under Ind AS for the same fiscal period (year ended 31 March 2026), so
headline figures are comparable **in period**. They are *not* comparable **in unit**:
HCLTech and Infosys print ₹ crore, while LTIMindtree, Tech Mahindra and Wipro print
₹ million. This is handled explicitly — see §5.

> Out of scope, by the brief and enforced by the system: share-price prediction,
> news/broker notes/websites, and investment advice.

---

## 2. Quick start

```bash
conda activate mlnb               # Python 3.11, torch 2.14 + CUDA, transformers 5.18
cp .env.example .env              # add GROQ_API_KEY and GOOGLE_API_KEY

./run.sh all                      # ingest -> chunk -> index -> metrics -> eval  (~25 min)
./run.sh app                      # Streamlit UI at http://localhost:8501
```

Step by step, if you want to watch it:

```bash
./run.sh ingest          # 5 PDFs  -> data/pages.jsonl      (~18 min, CPU bound)
./run.sh chunk           # pages   -> data/chunks.jsonl     (seconds)
./run.sh index bge-m3    # chunks  -> data/emb_bge-m3.npy   (GPU)
./run.sh metrics         # chart values + verification      -> data/metrics.csv
./run.sh eval            # ablation + refusal scores        -> eval/RESULTS.md
```

Ask a question without the UI, and audit any citation:

```bash
python src/answer.py "Compare the FY2026 attrition rates of HCLTech, Tech Mahindra and LTIMindtree"
python src/page_tool.py show Infosys 287          # print the cited page
python src/page_tool.py num 926240                # which pages carry this figure?
python src/page_tool.py grep "voluntary attrition" --company Wipro
```

---

## 3. How it works

```
5 PDFs (2,351 pages)
   │  pymupdf4llm 2.2 layout engine  ─ markdown, tables preserved as pipe tables
   │  PyMuPDF get_text()             ─ raw view, used as a coverage check + fallback
   ▼
pages.jsonl        company · report · FY · PDF page · printed page · md_coverage
   │  structure-aware chunking: tables never split across chunks;
   │  each table carries its heading and the sentence above it (that is where
   │  "INR million" / "% of revenue" actually lives)
   ▼
chunks.jsonl
   ├── BM25 (from scratch, digit-grouping-aware tokenizer)
   └── dense: bge-m3, normalised, cosine via one matmul
   ▼
per-company retrieval branches → RRF fusion → bge-reranker-v2-m3 cross-encoder
   │                                           (also the abstention signal)
   ▼
grounded generation (Groq gpt-oss-120b → Gemini fallback)
   │  G1 abstain if best relevance < threshold
   │  G2 every quote verified against the page it claims to come from
   │  G3 fail closed: no verified citation ⇒ "not found in the reports"
   ▼
answer + citations    |    verified metrics → charts
```

### Why these components (measured, not assumed)

| Decision | Alternatives tried | Why this one |
|---|---|---|
| **pymupdf4llm 2.2** for extraction | `pypdf`, `pdftotext -layout`, `PyMuPDF sort=True`, Docling | Only the layout engine kept table rows attached to their labels. `pypdf`/`pdftotext` reproduced prose fine but dissolved the financial tables; `sort=True` interleaved two-column pages into nonsense. Docling scores better on public table benchmarks but runs layout models per page — unaffordable against 2,351 pages. Measured cost: **0.46 s/page**. |
| **Two text views per page** | markdown only | The markdown view *reorders* blocks. A per-page `md_coverage` ratio guards against real loss; pages under 0.80 are also indexed from raw text, so nothing is unreachable. |
| **BM25 + dense hybrid** | either alone | Annual-report questions mix rare exact tokens (`2,27,181`, `EBIT`) with paraphrase (`how many people work there`). BM25 nails the first, dense the second. Scores from the two are not comparable, so they are fused by **rank** (RRF), not by score. See the ablation in `eval/RESULTS.md`. |
| **Local `bge-m3`** dense | `gemini-embedding-001`, `Qwen3-Embedding-0.6B` | The Gemini chat endpoints returned HTTP 503 repeatedly on this key, so an API on the query path would make retrieval fail with the quota. `bge-m3` runs on the GPU, is reproducible, and has no rate limit. Qwen3-Embedding-0.6B is also downloaded and benchmarked head-to-head by `eval/run_eval.py`. |
| **`bge-reranker-v2-m3`** cross-encoder | fused score only | It both reorders the shortlist and provides an *absolute* relevance number, which is what makes a principled refusal possible instead of a similarity threshold that drifts per query. |
| **Per-company branches with a quota** | one global ranking | Without it, a three-way comparison returns eight passages from whichever report happens to word things best, and one company silently disappears from the answer. |
| **Groq `gpt-oss-120b`, Gemini fallback** | single provider | Measured availability: Groq was consistently up; `gemini-3.8-flash`, `gemini-3.5-flash` and `gemini-flash-latest` all answered 503, and `gemini-2.5-flash` is 404 for new keys. Failover is automatic. |

---

## 4. Grounding, citations and refusal

Three guards sit between retrieval and the user. All three are visible in the UI, so a
judge can see *which* one fired.

1. **G1 — low relevance.** If the best cross-encoder score for the question falls below
   the threshold, the system refuses before calling an LLM.
2. **G2 — quote verification.** The model must return a verbatim quote plus the source
   id for every claim. Each quote is checked against the text of *that* chunk
   (whitespace/markup-normalised, with a token-overlap fallback). Citations that fail
   are dropped and shown in the UI under "rejected".
3. **G3 — fail closed.** If no citation survives G2, the prose is discarded and replaced
   with *"not found in the reports"*. An untraceable answer is treated as no answer.

Chart values go through a fourth check: the extracted number must **literally appear**
on the cited page (digit-grouping-insensitive). A value that fails is written to
`data/metrics.csv` with `verified=False` and its reason, and is excluded from the chart
unless you tick the box to inspect it.

---

## 5. Comparability — the trap in this use case

The five companies do not print the same units:

* HCLTech, Infosys → **₹ crore**
* LTIMindtree, Tech Mahindra, Wipro → **₹ million** (1 crore = 10 million)

Plotting those five numbers on one axis without touching them would make Wipro look
seven times larger than HCLTech. The system therefore keeps three things per value: the
figure **as printed**, its **unit as printed**, and a value converted to one canonical
unit. The chart states on screen whether the selection is like-for-like, and the
traceability table under every chart shows the original figure, unit, basis
(consolidated vs standalone, voluntary vs LTM attrition), page and quote.

Attrition carries the same hazard in words rather than units: HCLTech reports 12.5% *IT
services voluntary/LTM*, Tech Mahindra 12.1% *LTM voluntary for IT employees*,
LTIMindtree 13.3% *overall*. The answerer is instructed to surface that in `caveats`
rather than rank them silently.

---

## 6. Results

See **[`eval/RESULTS.md`](eval/RESULTS.md)** (regenerate with `python eval/run_eval.py`).

* **A. Retrieval ablation** — recall@k and MRR of the gold page for bm25-only,
  dense-only, hybrid RRF, and hybrid+rerank, across both embedding models.
* **B. End-to-end** — for 15 answerable questions: answered, citation precision
  (does a verified citation land on a gold page), and whether the expected figure
  appears. For 6 unanswerable questions: refused or not.

The gold pages are not hand-listed; `eval/build_gold_pages.py` searches the PDFs for
each defining figure and records **every** page that carries it, because a figure like
HCLTech's revenue is printed on 15 pages and retrieving any of them is correct. (That
script immediately caught one error in the hand-written set: Tech Mahindra PDF p.445
carries the *standalone* 489,270, not the consolidated 568,154.)

---

## 7. Repository layout

```
src/config.py           source register, model ids, thresholds — the only place
                        the corpus is defined
src/ingest.py           PDF -> pages.jsonl (markdown + raw + coverage check)
src/chunker.py          structure-aware chunking; tables kept whole
src/bm25.py             Okapi BM25 from scratch
src/embedder.py         bge-m3 dense + bge-reranker-v2-m3 cross-encoder (GPU)
src/index_build.py      dense index builder
src/retriever.py        per-company branches -> RRF -> rerank -> quota
src/llm.py              Groq primary, Gemini fallback, robust JSON extraction
src/answer.py           grounded answering + G1/G2/G3 guards
src/metrics_extract.py  chart values, verified by quote AND by digits-on-page
src/page_tool.py        citation-audit CLI (show / grep / num)
src/app.py              Streamlit UI
eval/gold_questions.json, eval/build_gold_pages.py, eval/run_eval.py
notes/FAILED_ATTEMPTS.md
```

---

## 8. Constraints, assumptions and known limitations

**Assumptions**

1. All five PDFs are machine-readable (verified: no OCR was needed anywhere).
2. All five cover the same Ind AS fiscal period, year ended 31 March 2026.
3. Consolidated figures are preferred over standalone unless a question says otherwise.
4. The PDF page number is the citation of record. Printed page labels are extracted
   best-effort and shown as a secondary hint, because annual reports restart or offset
   their printed numbering between sections.

**Known limitations**

* `section` labels can be attributed to the wrong heading, because the layout engine
  emits tables after their surrounding prose. Citations are unaffected — they are page
  based, not section based — but a section name shown in the UI is a hint, not evidence.
* Charts and infographics rendered as vector art (not text) are partially recovered as
  loose number/label runs. A figure that exists *only* inside such a graphic may be
  unreachable; the system refuses rather than guessing.
* Verification proves a number is printed on the cited page. It does not prove the
  number is the right *concept* for the question — that is what the `basis` column and
  the caveats are for.
* Only FY2026 and its FY2025 comparatives are in scope; earlier years are not.

---

## 9. Team contributions

> **To be completed by the team before the 4 pm code freeze** — three sentences per
> member, naming the part each person built, since each member is questioned
> individually on their own component.

* **[Member 1 — Priyadip Sau]** Built *(e.g. extraction and chunking: the
  two-view page model, the table-preserving chunker and the coverage guard)*.
  …
  …
* **[Member 2 — name]** Built *(e.g. retrieval: the from-scratch BM25, RRF fusion,
  per-company branches and the reranker integration)*.
* **[Member 3 — name]** Built *(e.g. grounding: the three guards, quote verification,
  the metric verifier and the Streamlit traceability views)*.

## 10. AI-assistant disclosure

An AI coding assistant was used, as the rules allow and encourage. How it was used and
how its output was **verified** is written up in `REPORT.md` §6, and every dead end it
and we hit is in [`notes/FAILED_ATTEMPTS.md`](notes/FAILED_ATTEMPTS.md).
