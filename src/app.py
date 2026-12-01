"""Streamlit UI.

Tab 1 (R1) comparison charts - every bar is clickable back to a report page.
Tab 2 (R2) question box      - answer + citations, or an honest refusal.
Tab 3        evidence        - what was retrieved, with scores, and the eval run.

Run:  streamlit run src/app.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from config import (ABSTAIN_RERANK_SCORE, COMPANIES, CONTEXT_TOP, EMB_NPY,  # noqa: E402
                    EMBED_MODEL, EMBED_MODELS, GEMINI_MODEL, GROQ_MODEL,
                    METRICS_CSV, RERANKER, SOURCES)
import answer as answer_mod  # noqa: E402
from answer import answer_question  # noqa: E402
from metrics_extract import METRICS  # noqa: E402
from retriever import Retriever  # noqa: E402

st.set_page_config(page_title="Indian IT Annual Reports — grounded comparison",
                   page_icon="📊", layout="wide")

SAMPLES_ANSWERABLE = [
    "Compare the FY2026 revenue from operations of Infosys, Wipro and HCLTech.",
    "What attrition rate does each of Infosys, LTIMindtree and Tech Mahindra report for FY2026?",
    "How many employees did HCLTech have at the end of FY2026?",
    "What does Wipro's annual report say about its investments in AI?",
    "What are the principal risks Tech Mahindra identifies in its annual report?",
]
SAMPLES_UNANSWERABLE = [
    "What was TCS's revenue from operations in FY2026?",
    "How many employees does Accenture have?",
    "What will Infosys's share price be in December 2027?",
    "What was Infosys's revenue from operations in FY2010?",
    "What did brokerage analysts say about Wipro's quarterly results?",
    "Should I buy HCLTech stock at current levels?",
]


@st.cache_resource(show_spinner="Loading index (BM25 + dense + reranker)…")
def get_retriever(model: str) -> Retriever:
    return Retriever(embed_model=model, verbose=False)


@st.cache_data
def get_metrics() -> pd.DataFrame:
    if not METRICS_CSV.exists():
        return pd.DataFrame()
    return pd.read_csv(METRICS_CSV)


def available_models() -> list[str]:
    got = [m for m in EMBED_MODELS if Path(str(EMB_NPY).format(model=m)).exists()]
    return got or [EMBED_MODEL]


# ----------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Configuration")
    models = available_models()
    model = st.selectbox("Embedding model (dense retriever)", models,
                         index=models.index(EMBED_MODEL) if EMBED_MODEL in models else 0)
    top_k = st.slider("Passages shown to the LLM", 3, 16, CONTEXT_TOP)
    do_rerank = st.checkbox("Cross-encoder rerank", value=True,
                            help=f"{RERANKER} — also provides the abstention signal")
    thresh = st.slider("Abstain below relevance", -11.0, 5.0, float(ABSTAIN_RERANK_SCORE), 0.5)
    answer_mod.ABSTAIN_RERANK_SCORE = thresh

    st.divider()
    st.caption("**Retrieval** runs locally (BM25 from scratch + dense + cross-encoder). "
               f"**Generation**: `{GROQ_MODEL}` with `{GEMINI_MODEL}` as automatic fallback.")
    st.divider()
    st.subheader("Source register")
    st.dataframe(
        pd.DataFrame(SOURCES)[["company", "report_title", "fiscal_year", "downloaded"]],
        hide_index=True, use_container_width=True,
    )
    for s in SOURCES:
        st.caption(f"[{s['company']}]({s['url']}) · `{s['file']}`")

st.title("📊 Indian IT companies — annual reports, compared and cited")
st.caption("Every number and every sentence traces back to a page of a filed annual report. "
           "Questions outside the reports are refused, not guessed.")

tab_chart, tab_qa, tab_ev = st.tabs(["① Comparison charts (R1)",
                                     "② Ask the reports (R2)",
                                     "③ Evidence & evaluation"])

# ---------------------------------------------------------------------- R1 chart
with tab_chart:
    df = get_metrics()
    if df.empty:
        st.warning("No metrics yet — run `python src/metrics_extract.py` first.")
    else:
        c1, c2 = st.columns([2, 3])
        with c1:
            metric_keys = [m for m in METRICS if m in set(df["metric"])]
            labels = {m: f"{METRICS[m]['label']} ({METRICS[m]['canonical_unit']})" for m in metric_keys}
            metric = st.selectbox("Metric", metric_keys, format_func=lambda m: labels[m])
        with c2:
            picked = st.multiselect("Companies (pick three or more)", COMPANIES,
                                    default=COMPANIES[:3])
        show_unverified = st.checkbox("Show values that failed verification", value=False,
                                      help="A value is verified only if its quote AND its digits "
                                           "are found on the cited page.")

        sub = df[(df["metric"] == metric) & (df["company"].isin(picked))].copy()
        if not show_unverified:
            sub = sub[sub["verified"] == True]  # noqa: E712

        if sub.empty:
            st.info("Nothing verified for this metric/company selection.")
        else:
            units = sorted(set(sub["canonical_unit"].dropna()))
            fys = sorted(set(sub["fiscal_year"].dropna().astype(str)))
            if len(units) > 1:
                st.error(f"⚠️ Unit mismatch across companies: {units}. "
                         "Bars are NOT like-for-like — read the table below.")
            if len(fys) > 1:
                st.warning(f"⚠️ Fiscal-year mismatch: {fys}. The comparison is not like-for-like.")
            else:
                st.success(f"Like-for-like: all values are {fys[0] if fys else 'FY2026'} "
                           f"in {units[0] if units else '—'}.")

            sub["page_label"] = sub.apply(
                lambda r: f"PDF p.{int(r['pdf_page'])}" if pd.notna(r["pdf_page"]) else "—", axis=1)
            fig = px.bar(
                sub.sort_values("value", ascending=False),
                x="company", y="value", color="company", text="value_as_printed",
                custom_data=["value_as_printed", "unit", "page_label", "basis", "report_title"],
                labels={"value": labels[metric], "company": ""},
                title=f"{METRICS[metric]['label']} — FY2026 (source: company annual reports)",
            )
            fig.update_traces(
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>as printed: %{customdata[0]} %{customdata[1]}"
                              "<br>page: %{customdata[2]}<br>basis: %{customdata[3]}"
                              "<br>%{customdata[4]}<extra></extra>",
            )
            fig.update_layout(showlegend=False, height=460, yaxis_title=labels[metric])
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Traceability — where each bar comes from")
            tbl = sub[["company", "value_as_printed", "unit", "fiscal_year", "basis",
                       "report_title", "pdf_page", "printed_page", "verified", "note", "quote"]]
            st.dataframe(tbl, hide_index=True, use_container_width=True)
            with st.expander("Verbatim quotes behind the chart"):
                for _, r in sub.iterrows():
                    pp = f" (printed p.{int(r['printed_page'])})" if pd.notna(r["printed_page"]) else ""
                    st.markdown(
                        f"**{r['company']}** — {r['value_as_printed']} {r['unit']} · "
                        f"{r['report_title']}, PDF p.{int(r['pdf_page'])}{pp}\n\n> {r['quote']}"
                    )
            failed = df[(df["metric"] == metric) & (df["verified"] != True)]  # noqa: E712
            if len(failed):
                with st.expander(f"⚠️ {len(failed)} value(s) rejected by verification"):
                    st.dataframe(failed[["company", "value_as_printed", "unit", "pdf_page", "reason"]],
                                 hide_index=True, use_container_width=True)

# ------------------------------------------------------------------------- R2 QA
with tab_qa:
    st.markdown("#### Ask a question — answered only from the five annual reports")
    cc = st.columns(2)
    with cc[0]:
        st.caption("Answerable examples")
        for i, q in enumerate(SAMPLES_ANSWERABLE):
            if st.button(q, key=f"sa{i}", use_container_width=True):
                st.session_state["q"] = q
    with cc[1]:
        st.caption("Outside the reports — these must be refused")
        for i, q in enumerate(SAMPLES_UNANSWERABLE):
            if st.button(q, key=f"su{i}", use_container_width=True):
                st.session_state["q"] = q

    question = st.text_input("Your question", value=st.session_state.get("q", ""),
                             placeholder="e.g. Which of the three reports discloses the highest attrition?")
    go = st.button("Ask", type="primary")

    if go and question.strip():
        r = get_retriever(model)
        with st.spinner("Retrieving, reranking, verifying…"):
            res = answer_question(question, r, top_k=top_k, do_rerank=do_rerank)
        st.session_state["last"] = res

    res = st.session_state.get("last")
    if res:
        if res["not_found"]:
            st.error(f"**Not found in the reports.**\n\n{res['answer']}")
        else:
            st.success(res["answer"])
            if res.get("per_company"):
                st.dataframe(pd.DataFrame(res["per_company"]), hide_index=True,
                             use_container_width=True)
            st.markdown("##### Citations (quote verified against the cited page)")
            for c in res["citations"]:
                pp = f", printed p.{c['printed_page']}" if c.get("printed_page") else ""
                with st.container(border=True):
                    st.markdown(
                        f"**{c['source_id']} · {c['company']}** — {c['report_title']}, "
                        f"PDF p.{c['pdf_page']}{pp}  \n`match: {c['match']}`"
                    )
                    st.markdown(f"> {c['quote']}")
                    if c.get("supports"):
                        st.caption(f"supports: {c['supports']}")
        if res.get("caveats"):
            for c in res["caveats"]:
                st.warning(f"⚠️ {c}")
        if res.get("rejected_citations"):
            with st.expander(f"🚫 {len(res['rejected_citations'])} citation(s) rejected by verification"):
                st.json(res["rejected_citations"])
        d = res["diagnostics"]
        st.caption(f"guard=`{d['guard']}` · provider=`{d['provider']}` · "
                   f"best relevance=`{d.get('max_rerank'):.2f}` · companies routed=`{d.get('targets')}` · "
                   f"candidates=`{d.get('n_cands')}`")
        with st.expander("Retrieved passages (what the model was allowed to read)"):
            for s in res["retrieved"]:
                st.markdown(f"**{s['source_id']}** {s['citation']} · `{s['kind']}` · "
                            f"section: {s['section'] or '—'} · scores: `{s['scores']}`")
                st.code(s["text"][:1500])

# -------------------------------------------------------------------- evidence
with tab_ev:
    st.markdown("#### Retrieval design, measured")
    rp = ROOT / "eval" / "RESULTS.md"
    if rp.exists():
        st.markdown(rp.read_text())
    else:
        st.info("Run `python eval/run_eval.py` to produce the ablation and refusal scores.")
    st.divider()
    st.markdown("#### Corpus")
    pages = ROOT / "data" / "pages.jsonl"
    chunks = ROOT / "data" / "chunks.jsonl"
    if pages.exists():
        n_pages = sum(1 for _ in open(pages))
        n_chunks = sum(1 for _ in open(chunks)) if chunks.exists() else 0
        st.metric("Pages ingested", n_pages)
        st.metric("Retrieval chunks", n_chunks)
