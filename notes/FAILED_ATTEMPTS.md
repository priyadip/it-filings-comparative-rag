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

## Structured output (Instructor + Pydantic)

11. **`instructor.Mode.TOOLS` with Groq — HTTP 400, unrepairable.**
    With tool-calling, Groq validates the tool arguments against the schema
    *server-side*. `gpt-oss-120b` improvised its own field names, emitting
    `{"source": "S1", "detail": "..."}` instead of `source_id`/`quote`, and the
    request was rejected with
    `tool call validation failed: ... missing properties: 'source_id', 'quote'`.
    The rejection happens before Instructor ever sees the output, so its
    re-prompting loop cannot repair it. `Mode.TOOLS_STRICT` does not exist for
    this provider (`Valid modes: json_mode, json_schema_mode,
    markdown_json_mode, tool_call`). Fixed by using `Mode.JSON`, where
    validation is Pydantic's and client-side, so Instructor re-prompts with the
    real validation error and the answer is repaired.

12. **`google-genai` SDK defaults to API version `v1` — 404 on the model.**
    `models/gemini-3-flash-preview is not found for API version v1`. The model
    only exists on `v1beta`. Fixed by pinning
    `http_options=types.HttpOptions(api_version="v1beta")`.
    Separately, `instructor.from_genai` needs `jsonref` installed or it raises
    `ConfigurationError` before any request is made.

## Retrieval quality — four measured failures and their fixes

13. **`activation_fn=None` on the cross-encoder silently applies a sigmoid.**
    "None" means "the model's configured default", which for
    `bge-reranker-v2-m3` is a sigmoid. Every score came back in (0, 1), so the
    abstention threshold expressed in logits could never fire. Measured on one
    pair: relevant 0.3196 / irrelevant 0.0000 under sigmoid, versus -0.76 /
    -10.85 with `torch.nn.Identity()`. Switched to Identity.

14. **The per-company branch query was polluted by the other companies' names.**
    Running "Compare the FY2026 revenue of Infosys, Wipro and HCLTech" verbatim
    inside the HCLTech branch spent most of the query's weight on the other two.
    The branch returned HCLTech pages about EPS and service lines instead of the
    revenue table, two of the three companies dropped out of the evidence, and
    the answerer refused — correctly, but uselessly. Fixed by stripping the
    other companies' aliases per branch (`_focus_query`).

15. **The cross-encoder was scoring pages against the multi-company question.**
    Judged against "compare Infosys, Wipro and HCLTech", every Wipro passage
    scored negative (-0.57 … -2.82) while HCLTech's scored +3.76 — the reranker
    was deciding which company the question was "really" about rather than which
    page answers it. Fixed by reranking each branch's candidates against that
    branch's own focused query.

16. **RRF starved the one page that mattered.**
    Wipro's consolidated P&L (PDF p.284, the page carrying 926,240) sits at
    dense rank 11 and BM25 rank 2,526 — "revenue from operations" is ubiquitous
    in a 548-page report. Reciprocal rank fusion therefore scored it below 24
    other chunks and it never reached the cross-encoder, which scores it -0.13,
    better than every chunk RRF *did* shortlist (best -0.42). Fixes, in order of
    effect: shortlist the union of each retriever's own top-K (not just the
    fused top-K); interleave branches round-robin before the global cap so
    truncation cannot delete a whole company; add deterministic domain query
    expansion (FY26/FY2026, attrition/voluntary/LTM, …); raise the context from
    8 to 12 passages so a three-way comparison gives each company 4 slots.
    Together these took the evidence-retrieved rate on a 12-figure probe from
    8/12 to 11/12.

17. **A per-retriever pick could sit outside the fused pool — `KeyError`.**
    Shortlisting from each retriever's top-K introduced candidates that had no
    entry in the RRF `pooled` dict, which crashed the rerank step. Caught by
    the retrieval probe, not by a unit test; such candidates are now given a
    pooled entry with `rrf = 0.0`.

## Abstention

18. **A relevance threshold alone cannot produce honest refusals.**
    Calibrating the cross-encoder score over the whole gold set
    (`eval/calibrate_threshold.py`) showed the distributions *overlap*:
    answerable questions span +0.24 … +7.93, unanswerable ones -0.47 … +4.08.
    The worst case is "What was TCS's revenue from operations in FY2026?" at
    **+4.08**, higher than 8 of the 15 answerable questions — its wording
    matches our revenue pages almost exactly. No single threshold separates
    them: the best one gets 17/21. So the threshold was left deliberately
    permissive and a separate guard (G0) refuses by company name, with quote
    and number verification (G2/G3) doing the real work.

## Units and the chart (the two errors that would have put a wrong bar on screen)

19. **The model reported a Note-number as a revenue figure.**
    Asked for Infosys's revenue from the consolidated P&L, it returned
    `value_as_printed: "2.18"`, `unit: "crore"` — the **Note No.** column of the
    table, not the amount. V1 (quote verifies) and V2 (digits are on the page)
    both pass, because 2.18 really is printed there. Fixed two ways: the
    extraction prompt now names the trap explicitly ("a Note/Note No. column
    holds cross-references, not values"), and a plausibility band per metric
    (V4) rejects a revenue of 2.18 INR crore outright.

20. **The model labelled Wipro's revenue INR crore; Wipro prints INR million.**
    `926,240` is correct and on the cited page (PDF p.284), but calling it crore
    instead of million overstates Wipro by 10x and would have made it the
    largest company in the chart. Neither V2 nor V4 catches it — 926,240 crore
    is not absurd on its face. Root cause: the page *does* print
    "(` in millions, except share and per share data, unless otherwise stated)",
    but the layout engine emitted that line outside the table block, so the
    chunk the model saw contained no unit at all and it guessed.
    Fixed at source and defensively:
      * `chunker.unit_declarations()` scans the whole page for unit statements
        and attaches them to every table chunk on that page ("Units on this
        page: ..."). Verified on all five consolidated P&L pages.
      * V5 cross-checks the reported unit against the unit the source register
        records for that company, and rejects a contradiction.
      * the revenue band was tightened to 5,000-400,000 INR crore (the largest
        of these five companies is Infosys at 1,78,650 crore).

## Rate limits

21. **Metric extraction ran at ~2.5 minutes per call.**
    Not a model problem: the Groq key is capped at **8,000 tokens per minute**
    (`x-ratelimit-limit-tokens: 8000`), and 12 untrimmed passages came to about
    7k tokens, so a single question consumed nearly the whole per-minute
    allowance and the SDK waited for the window to reset. A direct one-line
    request to the same model returned in 0.6 s, which is what ruled the model
    out as the cause. Fixed with a context budget (`CONTEXT_CHAR_BUDGET`, and a
    tighter one for single-metric extraction): the same extraction then took
    **2.2 s instead of ~150 s**, with no loss of accuracy — the passages are
    already ranked, so what gets trimmed is the tail the cross-encoder liked
    least.

## Refusals, again — the fallback undid them

22. **The no-LLM extractive fallback answered 4 of 6 unanswerable questions.**
    Adding the fallback (entry 21's fix) quietly destroyed the refusal
    behaviour that is the point of this use case. Measured: it quoted
    passages in answer to "What will Infosys's share price be in December
    2027?", "Should I buy HCLTech stock at current levels?", "What did
    brokerage analysts say…?" and "What was Infosys's revenue in FY2010?".
    Extraction has no judgement — it returns whatever overlaps the query.
    A score threshold cannot fix it: those four score +0.82, +0.27, -0.09 and
    -0.47, while legitimate questions A14 and A15 score +0.24 and +0.46.
    Fixed with guard **G0b**, which refuses by *intent* using the three
    categories the brief itself puts out of scope (share-price prediction,
    news/broker material, investment advice) plus an out-of-period rule with a
    deliberately generous FY2021-FY2026 window, since several reports print
    multi-year tables. Validated both directions: 4/4 caught, **0/15 false
    refusals**. All six unanswerable questions now refuse.

## Rate limits, again — and a probe that lied

23. **A small probe said the daily quota had reset. It had not.**
    A 500-token health check returned HTTP 200, so the LLM evaluation was
    relaunched — and every one of the 21 questions fell through to the
    extractive fallback. The real message, visible only with a realistically
    sized request, was
    `on tokens per day (TPD): Limit 200000, Used 198941, Requested 7366.
    Please try again in 45m24.624s`.
    There were about 1,059 tokens of headroom: enough for the probe, nowhere
    near enough for a 7.4k-token question. The lesson is that a health check
    must use a payload the size of the real workload, or it tests nothing.
    Nothing in the code was wrong here — `_is_daily_exhausted` correctly
    detected the per-day cap and failed over immediately, and the fallback
    carried the run — but the conclusion drawn from the probe was.

24. **Budget arithmetic worth knowing before planning a run.**
    One full end-to-end evaluation is ~21 x 7.4k = **155,000 tokens, 78% of
    the 200,000/day free allowance**, before the 25 metric extractions. The
    free tier supports roughly one evaluation per day. Groq's limiter also
    counts `max_completion_tokens` as *reserved* against the per-minute
    window, so an over-generous completion budget shrinks throughput even when
    the model ends up emitting far less.

## A failure that turned out to be mine, not the system's

25. **A15 scored 0.50 citation precision and 0/3 expected figures — the gold
    set was wrong.**
    The question is "How does LTIMindtree describe its revenue by geography in
    FY26?", but `build_gold_pages.py` had been told to anchor it to
    **4,763.8** — LTIMindtree's total *USD revenue*. That is the wrong figure
    for a geography question, and it also meant PDF p.257, the segment note
    carrying the absolute geographic revenue, was never listed as a gold page.
    The system cited p.100 and p.257 and answered with the 73.4 / 14.9 / 11.7
    revenue mix plus INR 310,583 / 63,231 / 49,262 Million, every one of which
    was confirmed printed on exactly those pages. It was scored half wrong for
    being right.
    Fixed by re-anchoring to the geography figures and allowing either framing
    (the report prints the mix *and* the +4.0% / +12.4% / +11.6% growth rates
    on the same page), and by teaching `ANCHORS` to accept several figures per
    company. Re-scoring used the stored citations with no new model call, so
    the system's answer predates the gold change — stated explicitly in the
    README because changing a gold set after seeing results is exactly the kind
    of thing that should be disclosed rather than quietly done.

26. **The smoke test in `src/llm.py` made a healthy system look broken.**
    It called the extractor with a stripped-down inline prompt, and the model
    duly reported the P&L table's "Note No." column (2.18) as the revenue
    figure — the very error the production prompt and the V1-V5 checks exist to
    prevent. Anyone running `python src/llm.py` as a health check would have
    concluded the pipeline was wrong. Replaced with a connectivity and
    schema-validation check that asserts the quote is correctly grounded.

## Restructure: offline / online / ui

27. **A blocklist of competitors was the wrong design.**
    Scope was first enforced with `out_of_scope_companies`, a hand-written list
    of ~28 peers (TCS, Accenture, Cognizant, ...). Wrong twice over:
      * it can never be complete — any peer not on the list walks straight
        through the guard;
      * it inverts the moment the corpus grows. Add TCS's annual report to
        `DOCs/` and "TCS" is still on the blocklist, so the system would refuse
        questions about a report it now holds.
    Replaced with an **allowlist**: the source register defines what is in
    scope, and any organisation-shaped span in a question that is not one of
    those companies or their aliases is out of scope. Detection uses a
    capitalised-span pattern minus a *generic* report/finance/geography
    vocabulary (273 words in `config/guardrails.yaml`, no company names), so it
    catches names it has never been told about — verified on "Acme
    Technologies", "Globex Consulting", "Initech", "Cognizant", "Tata
    Consultancy Services" — with **0 false positives** across all 15 answerable
    gold questions, and without mistaking "Ind AS", "North America", "Board of
    Directors" or "Management Discussion and Analysis" for a company.
    Two false positives had to be fixed on the way: "Should I" (missing modal
    and pronoun terms) and "North America And Europe" (a span joining two
    multi-word generic phrases, now stripped longest-first before the
    word-level check).

28. **A standalone figure was presented as consolidated — a 20% misstatement.**
    Asked to compare three companies, the answerer cited Infosys PDF p.254 and
    reported ₹1,48,819 crore *as consolidated*. That is the **standalone**
    figure; consolidated is ₹1,78,650 crore. The quote was verbatim and the
    digits were on the page, so V1 and V2 both passed — this is precisely the
    limitation already documented ("verification proves a number is printed on
    the cited page, not that it is the right *concept*").
    Root cause was identical to the earlier unit bug: the page declares
    "standalone" and says "the Company" nine times, but the chunk carrying the
    number contained no scope word at all. Fixed structurally —
    `chunker.scope_declaration()` attaches the page's statement scope to every
    table chunk, using the running header
    ("Notes to the Consolidated Financial Statements",
    "STANDALONE FINANCIAL STATEMENT UNDER IND AS") and falling back to the
    Indian reporting convention that "the Company" is the standalone entity and
    "the Group" the consolidated one. **11/11 correct** on the statement pages
    checked, and the same comparison now returns ₹1,78,650 crore for Infosys.

29. **The Qwen3 index was not actually L2-normalised.**
    `normalize_embeddings=True` left |norm-1| up to 3.9e-3, which quietly breaks
    the "cosine == dot product" assumption the whole dense path rests on. Caught
    by a new offline guardrail, not by inspection. `embedder.l2_normalise()` now
    forces exact unit norms regardless of a model's pooling behaviour, and both
    existing indexes were renormalised in place rather than rebuilt.

30. **My own unit guardrail over-matched, twice.**
    First it flagged every chunk containing "revenue from operations" (79%
    pass), sweeping in auditor-report indexes and tables of contents. Narrowed
    to chunks that state an actual grouped amount — still 79%, because the BRSR
    sustainability tables use revenue as the *denominator* of an energy, water
    or waste intensity ratio and correctly carry GJ or kilolitres instead of a
    currency. Excluding that context took it to **29/29**. A guardrail whose
    scope is wrong teaches you to ignore it, which is worse than not having it.

## Auto-registering a new report

31. **Inferring a company name from an annual-report PDF is unreliable, and the
    obvious signals are the worst ones.**
    Measured by deleting the register and rebuilding it from the five PDFs:
      * PDF metadata `author` gave **"Sameer Srivastava"** — the name of the
        person who produced one of the files. Dropped as a signal entirely.
      * most-frequent capitalised cover-page phrase gave
        **"CORPORATE OVERVIEW"**.
      * preferring the *fuller* name, by scanning 60 pages instead of 8 and
        ranking by word count, was worse again: "Infosys Singapore Pte",
        "HCLTech Career Shaper", "Mahindra Group", "The Wipro Innovation" —
        because the statutory pages name every entity in the group.
    What works: the name that is both frequent on the cover **and** present in
    the filename. 3/5 exact, and the other 2 ("LTM", "TechM") are what those
    covers actually print, so discovery is being faithful to the document. The
    inferred name is printed for review, and a wrong label is cosmetic — it
    changes how a citation reads, not whether it is correct.

32. **Fiscal year: "2025-26" names the year it ENDS in.**
    Reading the first number put four of the five reports a year out (FY2025
    instead of FY2026). Fixed by computing the end year from the span and by
    weighting "year ended March 31, YYYY" highest, since that phrase is
    authoritative. Now 5/5.

33. **The field that actually matters is the one that can be counted.**
    `inr_unit` decides whether 926,240 means ₹92,624 crore or ₹926,240 crore —
    a 10x error that already reached a chart once. It is inferred by counting
    the unit declared on every page that carries a financial statement and
    taking the majority, rather than read once and trusted: **5/5 correct**.
    Where a signal can be counted across a document, count it.

## Cross-company ranking questions

34. **"Which company has the highest attrition?" cannot be answered by
    retrieval, and three attempts proved it.**
    A ranking question has to surface the SAME concept for EVERY company at
    once, and nothing in a retrieval pipeline makes that happen:
      * run as a single undifferentiated search it scored -2.96 and was refused
        by G1, because no one passage answers a question about five reports;
      * fanned out per company it answered "HCLTech, at 12.5%" from a single
        citation - Wipro discloses 13.8%;
      * with comparative framing stripped from each branch query it reached 3 of
        5 companies and then picked LTIMindtree's **15.00%-25.09%**, which is
        the actuarial assumption range from the gratuity note, not its 13.3%
        attrition rate. Both are percentages on pages about employees, so
        nothing in the retrieval signal distinguishes them.
    The fix was not a better prompt. These questions are now answered from
    `data/metrics.csv`, where each value has already passed V1-V5, is normalised
    to one unit, and carries its page and quote - and the ordering is **computed
    in Python**, so the model is never asked to compare numbers. Result: all
    three ranking questions now cover 5/5 companies with correct ordering
    (attrition: Wipro 13.8 > LTIMindtree 13.3 > Infosys 12.6 > HCLTech 12.5 >
    Tech Mahindra 12.1) and each carries the per-company `basis`, so the fact
    that one company reports IT-services-only LTM attrition and another
    group-wide is stated rather than hidden.
    The lesson generalises: when a question needs one fact per entity, serve it
    from a verified table, and keep retrieval for the open questions where no
    table exists.

35. **Breaking the import cycle this exposed.**
    Adding the ranking module made `answer -> aggregate -> metrics_extract ->
    answer` a cycle. The real fault was older: `metrics_extract` importing
    `build_context` from `answer` is backwards layering. Lifted into
    `online/context.py`, which both now import.

## The ranking router hijacked a question it did not understand

36. **"Which company's employees are most happy with their manager?" was
    answered with a HEADCOUNT ranking.**
    The metric router matched keywords anywhere in the question, and the word
    "employees" is a headcount keyword. So a question about manager
    satisfaction returned "Infosys has the highest total headcount, at
    3,28,594" - confidently, with five verified citations, and completely beside
    the point. That is worse than the failure it replaced: a wrong answer to a
    different question is harder to notice than no answer.
    Fixed by matching only the SUBJECT of the comparison - the span after the
    ranking cue - plus an explicit stop-list of subjects that are plainly not
    tabled metrics (happy, satisfied, engagement, trust, culture, diversity,
    emissions, governance...). "most happy with their manager" yields the
    subject "happy with their manager", which matches nothing and falls through
    to retrieval. Validated on 13 routing cases, all correct, and the five
    hijack cases are now regression tests in online/eval/test_aggregate.py.

37. **A superlative over a measure only ONE report discloses.**
    Earlier output: "Wipro's employees show the highest reported trust in their
    manager at 83%". Audited against the PDFs:
      * the figure is **right** - Wipro PDF p.85 prints "trust in manager (83%)"
        in the Employee Engagement Survey's engagement-driver list;
      * "highest" is **unsupported** - searching all five reports for that
        measure returns 1 page, in Wipro. None of the other four disclose a
        comparable score, so there is nothing to be highest of.
    A superlative over a sample of one is not a comparison. The system now
    abstains on the ranking form of the question, which is the correct answer
    (the ranking genuinely cannot be determined), while the single-company
    form - "What does Wipro report about employee trust in their manager?" -
    returns "83% of associates trust their manager" with an exact-verified
    quote from p.85. The information stays reachable; only the false comparison
    is gone.

## The harness could report green while the guardrails failed

38. **`pytest` reported "2 passed" with a guardrail deliberately broken.**
    The suites record failures in a list and print a report, then exit non-zero
    from `main()`. That works when run directly, but pytest collected the two
    helpers named `test_scope_guards` / `test_quote_verification`, which return
    `None` and therefore always pass. Proved it by inverting the quote-overlap
    threshold: the direct run exited 1 while `pytest` said `2 passed in 0.10s`.
    Anyone wiring this into CI with pytest would have had a permanently green
    build over failing guardrails - worse than having no harness, because it
    actively reassures.
    Fixed by renaming those helpers to `check_*` so they are not collected, and
    giving every suite one asserting entry point, `test_all_checks_pass()`,
    which asserts `main() == 0`. Re-ran the same sabotage: pytest now reports
    `1 failed` and names the two broken checks.

39. **`run.sh guards` hid the state of every suite after the first failure.**
    With `set -e` the script aborted on the first failing suite, so a single
    offline failure told you nothing about online, ranking or UI. It now runs
    all four, prints which failed, and returns non-zero with a count.

## The harness found three more, including one it was written to prevent

40. **`scope_declaration` mislabelled the pages where it mattered most.**
    Financial-highlights tables print the consolidated and standalone columns
    side by side - HCLTech's shows 1,30,144 beside 55,031, Infosys's 1,78,650
    beside 1,48,819 - and the function asserted whichever scope it matched
    first, hiding the other column. That is the same class of error it was
    written to prevent, on the three pages most likely to produce it (HCLTech
    p.129, Infosys p.33, LTIMindtree p.139). Found by a unit test, not by use.
    The fix needed a second insight: raw word counts do not work, because
    narrative prose drowns out the headers - LTIMindtree p.139 says
    "consolidated" five times in sentences against one "Standalone" column
    header, so counting picks the wrong answer. The signal is the two words as
    **bare column headers**, each alone on its line. 14/14 pages correct, and
    those pages now carry "both shown on this page" so the model is told to
    pick a column instead of being told a single scope. 94 chunks carry the
    warning.

41. **The ranking path answered about five companies when three were named.**
    "Compare the FY2026 revenue of Infosys, Wipro and HCLTech" returned all
    five, because the A0 path ignored the companies the question named.
    Answering more than was asked is its own kind of wrong answer. The named
    companies are now passed through and the ranking is restricted to them.

42. **The ranking display mixed units and read backwards.**
    It showed each figure as printed, so the ranking listed "Wipro 926,240 INR
    million" beside "HCLTech 1,30,144 INR crore" - which reads as though Wipro
    is the larger company. The ordering underneath was correct (926,240 million
    IS 92,624 crore), but the presentation inverted it, which is no better than
    being wrong. Every ranked value is now stated in the chart's single unit
    with the printed figure beside it for traceability, and the printed form is
    suppressed when it differs only in digit grouping.
