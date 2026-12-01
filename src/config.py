"""Central configuration: source register, models, paths, thresholds.

Everything the pipeline needs to know about *which* reports it is allowed to
read lives here. The retriever/answerer never touch anything outside this set,
which is what makes "grounded solely in the annual reports" enforceable.
"""
from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "DOCs"
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

PAGES_JSONL = DATA_DIR / "pages.jsonl"
CHUNKS_JSONL = DATA_DIR / "chunks.jsonl"
EMB_NPY = DATA_DIR / "emb_{model}.npy"
METRICS_CSV = DATA_DIR / "metrics.csv"
METRICS_RAW = DATA_DIR / "metrics_raw.json"


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

# --------------------------------------------------------------------------
# SOURCE REGISTER  (title, fiscal year, URL, download date)  -- README mirrors this
# --------------------------------------------------------------------------
SOURCES = [
    {
        "company": "HCLTech",
        "ticker": "HCLTECH",
        "file": "hcl_tech-annual-report-2025-26.pdf",
        "report_title": "HCLTech Integrated Annual Report 2025-26",
        "fiscal_year": "FY2026",
        "fy_end": "2026-03-31",
        "url": "https://www.hcltech.com/investors/annual-reports",
        "downloaded": "2026-12-01",
        "reporting_currency": "INR crore / USD mn",
        "inr_unit": "INR crore",   # unit its financial statements are printed in
    },
    {
        "company": "Infosys",
        "ticker": "INFY",
        "file": "infosys-ar-26.pdf",
        "report_title": "Infosys Integrated Annual Report 2025-26",
        "fiscal_year": "FY2026",
        "fy_end": "2026-03-31",
        "url": "https://www.infosys.com/investors/reports-filings/annual-report.html",
        "downloaded": "2026-12-01",
        "reporting_currency": "INR crore / USD mn",
        "inr_unit": "INR crore",   # unit its financial statements are printed in
    },
    {
        "company": "LTIMindtree",
        "ticker": "LTIM",
        "file": "ltm-limited-ir-2025-26.pdf",
        "report_title": "LTIMindtree Integrated Annual Report 2025-26",
        "fiscal_year": "FY2026",
        "fy_end": "2026-03-31",
        "url": "https://www.ltimindtree.com/investors/financial-information/",
        "downloaded": "2026-12-01",
        "reporting_currency": "INR million / USD mn",
        "inr_unit": "INR million",   # unit its financial statements are printed in
    },
    {
        "company": "Tech Mahindra",
        "ticker": "TECHM",
        "file": "tech_mahindra-tml-integrated-annual-report-fy-2025-2026.pdf",
        "report_title": "Tech Mahindra Integrated Annual Report FY2025-26",
        "fiscal_year": "FY2026",
        "fy_end": "2026-03-31",
        "url": "https://www.techmahindra.com/investors/financial-and-annual-reports/",
        "downloaded": "2026-12-01",
        "reporting_currency": "INR crore / USD mn",
        "inr_unit": "INR million",   # unit its financial statements are printed in
    },
    {
        "company": "Wipro",
        "ticker": "WIPRO",
        "file": "wipro-Integrated-annual-report-2025-26.pdf",
        "report_title": "Wipro Integrated Annual Report 2025-26",
        "fiscal_year": "FY2026",
        "fy_end": "2026-03-31",
        "url": "https://www.wipro.com/investors/",
        "downloaded": "2026-12-01",
        "reporting_currency": "INR million / USD mn",
        "inr_unit": "INR million",   # unit its financial statements are printed in
    },
]

COMPANIES = [s["company"] for s in SOURCES]

# Alias table used for company routing of a question (lower-cased matching).
COMPANY_ALIASES = {
    "HCLTech": ["hcltech", "hcl tech", "hcl technologies", "hcl", "hcltech's"],
    "Infosys": ["infosys", "infy", "infosys'", "infosys's"],
    "LTIMindtree": ["ltimindtree", "ltim", "lti mindtree", "l&t infotech", "mindtree", "ltimindtree's"],
    "Tech Mahindra": ["tech mahindra", "techm", "tech m", "mahindra", "tech mahindra's"],
    "Wipro": ["wipro", "wipro's"],
}

# --------------------------------------------------------------------------
# Companies that are NOT in the corpus but are likely to be asked about.
# A question about one of these is refused by name (guard G0) rather than left
# to a relevance threshold: calibration showed "What was TCS's revenue in
# FY2026?" scores HIGHER on the reranker than most answerable questions,
# because the wording matches our revenue pages almost exactly.
OUT_OF_SCOPE_COMPANIES = [
    "tcs", "tata consultancy", "accenture", "cognizant", "capgemini", "ibm",
    "mphasis", "coforge", "persistent systems", "hexaware", "birlasoft",
    "zensar", "happiest minds", "oracle", "sap", "deloitte", "genpact",
    "dxc", "atos", "ltts", "cyient", "kpit",
    "sonata software", "tata elxsi", "newgen", "zoho", "microsoft", "google",
]

# Models  (all retrieval runs locally; only final generation uses an API)
# --------------------------------------------------------------------------
EMBED_MODELS = {
    "bge-m3": {"path": "BAAI/bge-m3", "dim": 1024, "query_prefix": "", "doc_prefix": ""},
    "qwen3-0.6b": {
        "path": "Qwen/Qwen3-Embedding-0.6B",
        "dim": 1024,
        "query_prefix": "Instruct: Given a question about an Indian IT company's annual report, retrieve the passage that answers it\nQuery: ",
        "doc_prefix": "",
    },
}
EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "bge-m3")
RERANKER = "BAAI/bge-reranker-v2-m3"

# Generation: Groq is primary (fast, reliable); Gemini is the automatic fallback.
GROQ_MODEL = "openai/gpt-oss-120b"
GEMINI_MODEL = "gemini-3-flash-preview"
# Groq first by default (fast, reliable), Gemini as fallback. Override with
# RAG_LLM_ORDER=gemini,groq - needed when Groq's 200,000 tokens-per-DAY cap
# is exhausted, since no amount of waiting clears that inside a session.
LLM_ORDER = [p.strip() for p in
             os.environ.get("RAG_LLM_ORDER", "groq,gemini").split(",") if p.strip()]

# --------------------------------------------------------------------------
# Retrieval / abstention knobs
# --------------------------------------------------------------------------
CHUNK_CHARS = 1400          # target chunk size (prose)
CHUNK_OVERLAP = 200
TABLE_MAX_CHARS = 3500      # tables above this are row-split with header repeated
CAND_PER_BRANCH = 60        # BM25 and dense candidates per sub-query
RRF_K = 60                  # reciprocal-rank-fusion constant
RERANK_TOP = 200            # global cap on pairs sent to the cross-encoder
RERANK_PER_BRANCH = 45      # candidates each company contributes to that pool.
                            # A global top-N by fused score starves a company
                            # whose best page one retriever ranks badly: Wipro's
                            # consolidated P&L is dense-rank 1 but BM25-rank
                            # 2,526, so RRF buried it and the cross-encoder -
                            # the accurate judge - never got to see it.
CONTEXT_TOP = 12            # how many chunks are shown to the LLM. 8 was too few
                            # for three-way comparisons: with a per-company
                            # quota, 8 gives each company under 3 slots, and
                            # Wipro's consolidated P&L lands 4th in its branch,
                            # so the comparison lost a company. 12 fixes it.
ABSTAIN_RERANK_SCORE = -2.0  # max cross-encoder logit below this => "not found".
                            # Deliberately permissive: calibration showed the
                            # answerable (+0.24..+7.93) and unanswerable
                            # (-0.47..+4.08) score ranges overlap, so G0/G2/G3
                            # carry the refusal logic, not this threshold.

# Context budget. The Groq key is capped at 8,000 TOKENS PER MINUTE, and 12
# untrimmed passages came to ~7k tokens - one question per 2.5 minutes. These
# caps keep a question near ~3.5k tokens without dropping anything the
# cross-encoder ranked highly.
CONTEXT_CHAR_BUDGET = 14000
CONTEXT_CHUNK_CHARS = 2000
