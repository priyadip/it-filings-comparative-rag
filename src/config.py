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
LLM_ORDER = ["groq", "gemini"]

# --------------------------------------------------------------------------
# Retrieval / abstention knobs
# --------------------------------------------------------------------------
CHUNK_CHARS = 1400          # target chunk size (prose)
CHUNK_OVERLAP = 200
TABLE_MAX_CHARS = 3500      # tables above this are row-split with header repeated
CAND_PER_BRANCH = 60        # BM25 and dense candidates per sub-query
RRF_K = 60                  # reciprocal-rank-fusion constant
RERANK_TOP = 40             # how many fused candidates go to the cross-encoder
CONTEXT_TOP = 8             # how many chunks are shown to the LLM
ABSTAIN_RERANK_SCORE = -2.0  # max cross-encoder logit below this => "not found"
