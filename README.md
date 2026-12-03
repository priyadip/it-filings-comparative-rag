# Indian IT companies — annual reports, compared and cited

*Practice project — Use Case 2: compare and analyse the annual reports of NSE-listed
Indian IT companies.*

**Author:** Priyadip Sau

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

## Learn the concepts

New to this code, or revising for an interview? Start with
**[`Learn.ipynb`](Learn.ipynb)**.

It walks every concept in the project with the theory first and the file to open
next to it: PDF parsing and why the layout engine, the five chunking strategies and
the two caption bugs that cost 10x and 20%, sparse versus dense embeddings with the
BM25 and cosine maths, RRF fusion and bi- versus cross-encoder reranking, the local
and remote models with their dimensions, why Pydantic and LiteLLM earn their place,
every evaluation metric used **and** the ones deliberately skipped (nDCG, MAP,
RAGAS, BLEU, LLM-as-judge) with the reason, plus a short Streamlit primer. Every
section ends with a one-paragraph interview answer, and all 18 code cells run
against the real index.

## 2. Quick start

```bash
conda activate mlnb               # Python 3.11, torch 2.14 + CUDA, transformers 5.18
cp .env.example .env              # add GROQ_API_KEY and GOOGLE_API_KEY

./run.sh all                      # ingest -> chunk -> index -> metrics -> guards -> evals
./run.sh app                      # Streamlit UI at http://localhost:8501
```

Step by step, if you want to watch it:

```bash
./run.sh ingest              # 5 PDFs -> data/pages.jsonl       (~18 min, CPU bound)
./run.sh chunk               # pages  -> data/chunks.jsonl      (seconds)
./run.sh index bge-m3        # chunks -> data/emb_bge-m3.npy    (GPU, ~3 min)
./run.sh metrics             # chart values, verified 5 ways -> data/metrics.csv
./run.sh guards              # every guardrail suite       (fast, no API)
./run.sh eval-retrieval      # recall@k / MRR ablation     (no API)
./run.sh eval-answers        # grounding, citations, refusals  (~11 min, uses quota)
./run.sh providers           # which LLM providers are reachable
```

Run it with **no network at all** — the local model answers instead:

```bash
RAG_LLM_ORDER=local ./run.sh eval-answers
```

Ask a question without the UI, and audit any citation:

```bash
export PYTHONPATH=.
python online/answer.py "Compare the FY2026 attrition rates of HCLTech, Tech Mahindra and LTIMindtree"
python offline/page_tool.py show Infosys 287      # print the cited page
python offline/page_tool.py num 926240            # which pages carry this figure?
python offline/page_tool.py grep "voluntary attrition" --company Wipro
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
per company:  focused query → domain expansion → BM25 + dense per variant
              → RRF  →  shortlist = union of each retriever's top-K
   ▼
bge-reranker-v2-m3 cross-encoder, each branch judged against its own query
   │            (raw logits; also the abstention signal)
   ▼
grounded generation — Instructor + Pydantic (Groq gpt-oss-120b → Gemini)
   │  G0 refuse by name if the question is about a company we do not hold
   │  G1 abstain if best relevance < threshold (deliberately permissive)
   │  G2 every quote verified against the page it claims to come from,
   │     and every number in the quote must appear on that page
   │  G3 fail closed: no verified citation ⇒ "not found in the reports"
   ▼
answer + citations    |    verified metrics → charts
```

The Pydantic schemas in [`online/schemas.py`](online/schemas.py) are part of the grounding
contract, not boilerplate: an answer that is not `not_found` **must** carry at least one
citation, a `not_found` answer may not also carry prose, and a citation must name a
source id that was in the prompt with a quote long enough to check. When the model
violates one, Instructor re-prompts it with the validation error, so a malformed answer
is repaired rather than silently degrading into a refusal.

### Why these components (measured, not assumed)

| Decision | Alternatives tried | Why this one |
|---|---|---|
| **pymupdf4llm 2.2** for extraction | `pypdf`, `pdftotext -layout`, `PyMuPDF sort=True`, Docling | Only the layout engine kept table rows attached to their labels. `pypdf`/`pdftotext` reproduced prose fine but dissolved the financial tables; `sort=True` interleaved two-column pages into nonsense. Docling scores better on public table benchmarks but runs layout models per page — unaffordable against 2,351 pages. Measured cost: **0.46 s/page**. |
| **Two text views per page** | markdown only | The markdown view *reorders* blocks. A per-page `md_coverage` ratio guards against real loss; pages under 0.80 are also indexed from raw text, so nothing is unreachable. |
| **BM25 + dense hybrid** | either alone | Annual-report questions mix rare exact tokens (`2,27,181`, `EBIT`) with paraphrase (`how many people work there`). BM25 nails the first, dense the second. Scores from the two are not comparable, so they are fused by **rank** (RRF), not by score. See the ablation in `eval/RESULTS.md`. |
| **A local dense model**, not an embedding API | `gemini-embedding-001` | The Gemini endpoints returned HTTP 503, and later 429, repeatedly on this key. An API on the query path makes *retrieval itself* fail whenever the quota does — which happened twice during this build. A local model runs on the GPU, is reproducible, and has no rate limit. |
| `bge-m3` **vs** `Qwen3-Embedding-0.6B` | both built, both measured | **The measurement contradicted my initial choice, and the README is corrected rather than the result buried.** `bge-m3` was chosen because it was already cached locally. On the gold set, Qwen3-Embedding-0.6B *dense-only* reaches **MRR 0.923 / r@1 0.85**, beating the best `bge-m3` configuration (**0.885 / 0.77**), and it encodes faster (149 s vs 198 s for 12,421 chunks). Both indexes ship; `RAG_EMBED_MODEL` picks one. Caveat in §6: n=13. |
| **`bge-reranker-v2-m3`** cross-encoder | fused score only | It both reorders the shortlist and provides an *absolute* relevance number, which is what makes a principled refusal possible instead of a similarity threshold that drifts per query. |
| **Per-company branches with a quota** | one global ranking | Without it, a three-way comparison returns passages from whichever report happens to word things best, and one company silently disappears from the answer. Each branch also gets its *own* focused query, and is reranked against that query — judged against the full three-company question, every Wipro passage scored negative while HCLTech's scored +3.76. |
| **Shortlist = union of each retriever's top-K** | fused top-N only | RRF is a good *ranker* but a poor *recall* mechanism. Wipro's consolidated P&L is dense-rank 1 … 11 but BM25-rank 2,526, so RRF buried it below 24 other chunks and the cross-encoder never saw it — though it scores that page best of all. |
| **Deterministic query expansion** | LLM query rewriting | A fixed synonym map for annual-report vocabulary (FY26↔FY2026, attrition↔voluntary/LTM, headcount↔total employees) costs no API call and no latency, and is reproducible. |
| **Instructor + Pydantic** | hand-rolled JSON parsing | Validation happens before we see the output and failures are re-prompted automatically, so the grounding invariants are enforced on every call instead of re-checked at each call site. |
| **Groq `gpt-oss-120b`, Gemini fallback** | single provider | Measured availability: Groq was consistently up; `gemini-3.8-flash`, `gemini-3.5-flash` and `gemini-flash-latest` all answered 503, and `gemini-2.5-flash` is 404 for new keys. Failover is automatic. |

---

## 4. Grounding, citations and refusal

Four guards sit between retrieval and the user. Each is visible in the UI, so you can
see *which* one fired.

1. **G0 — out-of-scope company.** A question about a company whose report is not in the
   corpus (TCS, Accenture, Cognizant, …) is refused by name, and the refusal says which
   five reports *are* in scope.
2. **G1 — low relevance.** If the best cross-encoder logit falls below the threshold,
   the system refuses before calling an LLM. Deliberately permissive — see below.
3. **G2 — quote verification.** The model must return a verbatim quote plus the source
   id for every claim. Each quote is checked against the text of *that* chunk
   (whitespace/markup-normalised, with a token-overlap fallback) **and** every number in
   the quote must appear on that page. Citations that fail are dropped and shown in the
   UI under "rejected".
4. **G3 — fail closed.** If no citation survives G2, the prose is discarded and replaced
   with *"not found in the reports"*. An untraceable answer is treated as no answer.

### Ranking questions take a different path (A0)

"Which company has the highest attrition?" is not the same problem as "what was
<company>'s revenue?". It needs the *same concept* for *every* company at once, and
retrieval cannot guarantee that. Measured, it failed three different ways: refused
outright as a single search (relevance −2.96); answered from one citation ("HCLTech,
12.5%" when another report discloses 13.8%); and, with comparative framing stripped,
covering 3 of 5 companies and picking one report's **actuarial assumption range
(15.00%–25.09%)** over its 13.3% attrition rate — both are percentages on pages about
employees, so no retrieval signal separates them.

So ranking questions are answered from `data/metrics.csv` instead, where every value has
already passed V1–V5, is normalised to one unit, and carries its page and quote — and
**the ordering is computed in Python**. The model is never asked to compare numbers,
which is both the step it is least reliable at and the easiest to check without it.

```
Which company has the highest attrition rate?
  → Wipro 13.8% > LTIMindtree 13.3% > Infosys 12.6% > HCLTech 12.5% > Tech Mahindra 12.1%
    [5 citations, one per company, each a verified page + quote]
    ⚠ the companies scope this measure differently (IT-services-only LTM vs group-wide)
```

Routing is deliberately narrow, and had to be narrowed after it went wrong: matching
keywords anywhere in the question sent *"which company's employees are most happy with
their manager?"* to **headcount**, because the word "employees" appears in it — answering
a different question confidently, which is worse than not answering. Only the **subject**
of the comparison is matched now (the span after "highest"/"most"/…), with a stop-list for
subjects that are plainly not tabled metrics. Anything unmappable falls through to
retrieval, which can at least refuse honestly.

A worked example of that honest refusal: *"which company's employees are most happy with
their manager?"* abstains, because **only one** of the five reports discloses such a score
(Wipro, "trust in manager (83%)", PDF p.85). A superlative over a sample of one is not a
comparison. Asked directly — *"What does Wipro report about employee trust in their
manager?"* — it returns 83% with an exact-verified quote. The information stays reachable;
only the false comparison is gone.

### Why the threshold is not the refusal mechanism

Calibrating the cross-encoder over the whole gold set
([`online/eval/calibrate_threshold.py`](online/eval/calibrate_threshold.py)) showed the answerable and
unanswerable score distributions **overlap**: answerable spans +0.24 … +7.93,
unanswerable -0.47 … +4.08. *"What was TCS's revenue from operations in FY2026?"* scores
**+4.08** — higher than 8 of the 15 answerable questions — because its wording matches
our revenue pages almost exactly. The best single threshold gets 17/21. A system that
refused on relevance alone would therefore either answer TCS questions from Infosys
pages or refuse legitimate ones, which is why G0 refuses by name and G2/G3 do the real
work.

### Chart values are checked five ways

A value only reaches a bar if:

| | check | why it exists |
|---|---|---|
| **V1** | the quote verifies against the cited chunk | the claim must be traceable |
| **V2** | the digits literally appear on that page | stops a plausible invented figure |
| **V3** | the unit is recognised and converted to the chart's unit | ₹ crore vs ₹ million |
| **V4** | the result falls in a plausible band for the metric | added after the model reported **`2.18`** as Infosys's revenue — the *Note-number column* of the P&L table, which passes V1 and V2 because 2.18 genuinely is printed on that page |
| **V5** | the unit does not contradict the company's printed convention | added after the model labelled Wipro's `926,240` as **INR crore** when Wipro prints INR *million* — a 10× overstatement that V2 and V4 both wave through, because 926,240 crore is not absurd on its face |

V5's root cause was structural and was also fixed at source: the unit line
*"(₹ in millions, except share and per share data)"* is printed on Wipro's P&L page but
the layout engine emitted it outside the table block, so the extractor had no unit and
guessed. The chunker now scans each page for unit declarations and attaches them to
every table chunk on that page (`Units on this page: …`). The register cross-check
stays as the backstop.

Values that fail any check are written to `data/metrics.csv` with `verified=False` and
the reason, and are excluded from the chart unless you tick the box to inspect them.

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

Full tables and the answer transcript are in **[`online/eval/RESULTS.md`](online/eval/RESULTS.md)**
(regenerate per stage; see §8).

### A. Retrieval ablation — gold page in top-k (n = 13 questions)

| config | r@1 | r@3 | r@5 | MRR | s/query |
|---|---|---|---|---|---|
| bm25-only | 0.46 | 0.85 | 0.92 | 0.644 | 0.02 |
| dense-only `bge-m3` | 0.85 | 0.92 | 0.92 | 0.896 | 1.07 |
| hybrid RRF `bge-m3` | 0.69 | 0.92 | 0.92 | 0.817 | 0.09 |
| hybrid + rerank `bge-m3` | 0.85 | **1.00** | **1.00** | 0.923 | 1.35 |
| **dense-only `qwen3-0.6b`** | **0.92** | **1.00** | **1.00** | **0.962** | 0.59 |
| hybrid RRF `qwen3-0.6b` | 0.85 | 0.85 | **1.00** | 0.881 | 0.08 |
| hybrid + rerank `qwen3-0.6b` | 0.77 | 0.92 | **1.00** | 0.865 | 0.95 |

Four findings, three of which went against expectation:

1. **BM25 alone is the weakest option** (MRR 0.644). "Revenue from operations" appears on
   15 pages of one report, so lexical matching cannot tell the consolidated P&L from an
   energy-intensity ratio that happens to divide by it.
2. **RRF fusion scores *worse* than dense alone** (0.817 vs 0.896 for `bge-m3`). Fusing a
   strong dense ranking with a noisy lexical one drags good pages down — the Wipro case
   generalised. Hybrid earns its place only **with** the cross-encoder, which lifts
   `bge-m3` from 0.896 to 0.923. So what the pipeline needs from BM25 is *recall into the
   shortlist*, not ranking.
3. **Enriching chunk captions improved retrieval, not just correctness.** Attaching each
   page's unit declarations and statement scope (standalone vs consolidated) to its table
   chunks was done to stop two misstatements; it also raised **every** configuration —
   `bge-m3` hybrid+rerank 0.885 → 0.923, `qwen3` dense-only 0.923 → 0.962, even bm25-only
   0.599 → 0.644. Context that makes a number safe to cite also makes its page easier to
   find.
4. **Reranking *hurts* the stronger embedder here** (`qwen3` 0.962 → 0.865), while clearly
   helping the weaker one. With n=13 that is 1–2 questions and must not be over-read, but
   it is the opposite of the usual assumption and is reported rather than hidden.

**The default is still hybrid + cross-encoder rerank on `bge-m3`**, for two reasons that
the table alone does not show: the cross-encoder supplies the absolute relevance score
that guard G1 needs (a dense cosine has no such scale), and it is the configuration that
behaves consistently across both embedders. `RAG_EMBED_MODEL=qwen3-0.6b` switches index.

Caveat, stated plainly: **n = 13**. One question is worth 0.077 recall, so differences
under about 0.15 are not resolvable. These numbers justify the pipeline *shape*; they are
too small to crown an embedding model.

### B. End-to-end behaviour

Two paths are measured separately, because they are different systems.

**LLM path (`gpt-oss-120b`) — the real system, complete run:**

| | result |
|---|---|
| Answerable questions answered | **15 / 15** |
| Mean citation precision (verified citation lands on a gold page) | **1.000** |
| Unanswerable questions refused | **6 / 6** |
| API errors or fallbacks | **0** |

Every answer passed all four guards (`guard=passed`), and no citation was rejected by
quote or number verification. Refusals split across both scope guards: G0 by company
(Accenture, TCS) and G0b by intent (prediction, broker commentary, out-of-period,
investment advice).

**Extractive fallback (no LLM at all) — also a complete run:** answers 15/15 and refuses
6/6, but mean citation precision is only ≈**0.57**, because it quotes four spans broadly
instead of selecting one. That gap is the honest cost of running without a model, and is
why the fallback is labelled on screen rather than presented as equivalent.

> **One gold-set correction, made after seeing the result — disclosed deliberately.**
> A15 ("How does LTIMindtree describe its revenue by geography?") first scored 0.50
> precision and 0/3 on expected figures. The cause was my gold set, not the system: the
> question had been anchored to **4,763.8**, LTIMindtree's total *USD revenue*, for a
> question about *geography*; and PDF p.257, the segment note carrying the absolute
> geographic figures, was never listed as a gold page. The system had cited p.100 and
> p.257 and answered with the 73.4 / 14.9 / 11.7 revenue mix plus absolute figures of
> INR 310,583 / 63,231 / 49,262 Million — all of which were confirmed present on exactly
> those pages. The anchor is corrected and `expect_contains` now accepts either framing
> (the report prints the mix *and* the +4.0% / +12.4% / +11.6% growth rates on the same
> page). Re-scoring used the **stored citations**, with no new model call, so the answer
> was fixed before the gold set changed — there is no tuning to the result on the system
> side. A10 and A11, flagged at 0.67 and 0.50 in the earlier corrupted run, score 1.00
> here.

**Budget arithmetic, worth knowing before planning a run.** A full end-to-end pass costs
about 21 × 7.4k ≈ **155,000 tokens — 78% of the entire 200,000 token/day free allowance**
— on top of 25 metric extractions. The free tier supports roughly one evaluation per day.
The retrieval ablation in §A needs no API and can be re-run freely.

Refusals: **6/6**, split between the two scope guards — G0 by company (Accenture, TCS)
and G0b by intent (prediction, broker commentary, out-of-period, investment advice).

> **Measurement integrity.** An earlier run of this section was discarded, not reported.
> Four questions had come back `answered=False` and were scored as honest abstentions;
> they were HTTP 429s from a retry backoff too short for a 60-second token window.
> Re-tested against a reachable provider, two of them answered correctly with
> exact-verified quotes. `run_eval.py` now records an API failure as `errored`, excludes
> it from the scores, and names it in a warning above the table — an infrastructure
> failure is not model behaviour and must not be published as one.

The gold pages are not hand-listed; `offline/eval/build_gold_pages.py` searches the PDFs for
each defining figure and records **every** page that carries it, because a figure like
HCLTech's revenue is printed on 15 pages and retrieving any of them is correct. (That
script immediately caught one error in the hand-written set: Tech Mahindra PDF p.445
carries the *standalone* 489,270, not the consolidated 568,154.)

---

## 7. Adding another company — drop the PDF and run the offline pipeline

```bash
cp some-company-annual-report.pdf DOCs/
./run.sh all        # discover -> ingest -> chunk -> index -> metrics -> guards -> evals
```

That is the whole procedure. `offline/discover.py` runs first, finds any PDF in `DOCs/`
that is not yet in the register, infers what it needs and merges an entry into
[`config/sources.yaml`](config/sources.yaml). Existing entries, including hand-edits, are
never overwritten.

**What is inferred, and how reliable it is.** Measured by deleting the whole register and
rebuilding it from the five PDFs alone:

| field | result | how |
|---|---|---|
| `inr_unit` (₹ crore vs ₹ million) | **5/5 correct** | counts the unit declared on every page carrying a financial statement, and takes the majority |
| `fiscal_year` | **5/5 correct** | "year ended March 31, 2026" is weighted highest; a "2025-26" span is read as the year it *ends* in |
| `company` | 3/5 exact, 2/5 a faithful abbreviation | the name that is both frequent on the cover pages **and** present in the filename |

`inr_unit` is the field that matters most — mislabelling ₹ million as ₹ crore overstates a
company tenfold — and it is the one that is fully data-driven, so it is also the one the
discovery step is most careful about.

The two inexact names are worth explaining, because they are not really errors: those
cover pages genuinely print **"LTM"** and **"TechM"**, so discovery reports what the
document says. Reaching deeper into the report for a "fuller" name was tried and was
*worse* — it returned group subsidiaries ("Infosys Singapore Pte", "HCLTech Career
Shaper"), because the statutory pages name every entity in the group. So the inferred
name is printed prominently for review, and a wrong label is cosmetic: it changes how
citations read, not whether they are correct.

Everything downstream follows automatically:

* the retriever gains a company branch and a quota slot;
* the answerer's prompt regenerates its unit-convention paragraph from the register, so
  the model is *told* the new company's unit instead of guessing it;
* the chart extracts every metric for it and verifies them the same five ways;
* the UI's example questions and company filters update themselves;
* scope detection accepts it immediately — and because scope is an allowlist derived from
  the register, a company that *used* to be out of scope becomes answerable the moment its
  report is added, with no list to update;
* three offline guardrails check that the register and the built corpus agree in both
  directions, so a renamed company or an unregistered PDF fails loudly rather than
  silently.

Only the *evaluation* needs human input, because ground truth cannot be inferred: add
questions to `offline/eval/gold_questions.json` with an `anchors` entry naming the
defining figure, and `build_gold_pages.py` finds every page carrying it. The system works
without this; you just have no measurement of it.

## 8. Repository layout

Three stages, each with its own `eval/` folder holding that stage's evaluations and
guardrail suites, and a `config/` folder holding everything that is data rather than
logic.

```
config/                     all configuration; no company name lives in code
  sources.yaml              THE source register - this file defines the corpus
  retrieval.yaml            extraction, chunking, embedding, reranking, retrieval
  providers.yaml            LLM providers: model string, limits, reasoning, keys
  metrics.yaml              the metrics the charts compare
  guardrails.yaml           thresholds, scope lists, period window

offline/                    everything BEFORE an LLM is involved
  settings.py               loads the YAML; paths; the source register
  ingest.py                 PDF -> pages.jsonl (markdown + raw + coverage check)
  chunker.py                tables kept whole; page unit declarations attached
  bm25.py                   Okapi BM25, from scratch
  embedder.py               dense encoder + cross-encoder, exact L2 normalisation
  index_build.py            dense index builder
  retriever.py              focused per-company queries -> expansion -> BM25 +
                            dense -> RRF -> union shortlist -> rerank -> quota
  page_tool.py              citation-audit CLI (show / grep / num)
  eval/
    gold_questions.json     15 answerable + 6 unanswerable, with `anchors`
    build_gold_pages.py     derives complete gold pages from the PDFs
    run_retrieval_eval.py   recall@k / MRR ablation (no API, re-run freely)
    test_offline_guards.py  corpus guardrails: coverage, table integrity, units,
                            citability, index agreement

online/                     the LLM call - provider-independent
  settings.py               providers and guardrail parameters, from YAML
  client.py                 LiteLLM + Instructor; no platform-specific branches
  schemas.py                Pydantic models whose validators are the contract
  guards.py                 G0 / G0b / G2 guardrail implementations
  answer.py                 grounded answering, all four guards
  extractive.py             no-LLM fallback (verbatim spans + citations)
  metrics_extract.py        chart values, verified five ways (V1-V5)
  llm/
    local_runtime.py        in-process local model: no key, no network, no quota
  eval/
    run_answer_eval.py      grounding, citation precision, refusals
    calibrate_threshold.py  measures the abstention threshold
    test_guards.py          guardrail regression tests (no API)

ui/
  app.py                    Streamlit: charts, question box, evidence
  eval/
    test_ui_data.py         would the charts render, and would they mislead?

notes/FAILED_ATTEMPTS.md    every dead end, with the measurement behind it
run.sh                      ./run.sh all | guards | eval | app | providers | ...
```

### Provider independence

`online/` names no platform. Every hosted call goes through **LiteLLM**, which speaks one
OpenAI-shaped protocol to ~100 backends, and **Instructor** validates the reply against a
Pydantic model and re-prompts on a validation error. A provider is a YAML entry:

```yaml
providers:
  groq:
    model: groq/openai/gpt-oss-120b     # LiteLLM model string
    api_key_env: GROQ_API_KEY
    reasoning: true                      # spends hidden reasoning tokens
    reasoning_effort: low
    limits: {tokens_per_minute: 8000, tokens_per_day: 200000}
```

Everything platform-specific is data: the model string, which env var holds the key,
whether the model reasons (and so needs a bigger budget), its token budget, and the rate
limits the retry policy must respect. Switching to NVIDIA NIM, OpenRouter, Bedrock or a
vLLM server is a YAML edit — commented examples are in the file. `RAG_LLM_ORDER`
overrides the failover order at runtime.

### Running the LLM locally

`online/llm/local_runtime.py` runs a model in-process: no key, no network, no quota. It
is last in the failover order, and it exists because **both** API keys hit their daily
token caps during this build, mid-evaluation.

Model choice was measured against this machine rather than assumed: the GPU has
**50.8 GB** of VRAM, so **Qwen2.5-14B-Instruct at bfloat16 (~28 GB)** fits comfortably
alongside bge-m3 and the cross-encoder, and follows a JSON schema far more reliably than
the 0.5B/1.5B models that were already cached — which matters when the answer contract is
a validated Pydantic object rather than free text. Instructor cannot wrap a raw
`transformers` pipeline, so the same validate-and-re-prompt repair loop is implemented
against the identical `response_model`. Override with `RAG_LOCAL_MODEL`.

```bash
RAG_LLM_ORDER=local ./run.sh eval-answers     # evaluate with no network at all
```

## 9. Constraints, assumptions and known limitations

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

## 10. Author

Built end to end by **Priyadip Sau**: PDF extraction and the two-view page model, the
table-preserving chunker, the from-scratch BM25 and the hybrid retriever, the three
grounding guards with quote and number verification, the metric extractor behind the
charts, the evaluation harness and the Streamlit UI.

## 11. AI-assistant disclosure

An AI coding assistant (Claude) was used while building this. What it was used for and
how its output was **verified** is written up in `REPORT.md`; every dead end hit along
the way is recorded in [`notes/FAILED_ATTEMPTS.md`](notes/FAILED_ATTEMPTS.md).
