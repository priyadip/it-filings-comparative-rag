"""Offline-stage settings: paths, the source register, and retrieval knobs.

Everything here is loaded from `config/*.yaml`, so changing the corpus or a
retrieval parameter is a configuration edit rather than a code change. This
module is the base layer: `online/` and `ui/` both import it.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DOCS_DIR = ROOT / "DOCs"
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

PAGES_JSONL = DATA_DIR / "pages.jsonl"
CHUNKS_JSONL = DATA_DIR / "chunks.jsonl"
EMB_NPY = DATA_DIR / "emb_{model}.npy"
METRICS_CSV = DATA_DIR / "metrics.csv"
METRICS_RAW = DATA_DIR / "metrics_raw.json"

_cache: dict[str, Any] = {}


def load_yaml(name: str) -> dict:
    """Load and cache config/<name>.yaml."""
    if name not in _cache:
        path = CONFIG_DIR / f"{name}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"missing config file: {path}")
        _cache[name] = yaml.safe_load(path.read_text()) or {}
    return _cache[name]


def load_dotenv() -> None:
    """Read .env into the environment without overwriting what is already set."""
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv()

# --------------------------------------------------------------- source register
_sources_doc = load_yaml("sources")
SOURCES: list[dict] = _sources_doc["sources"]
COMPANY_ALIASES: dict[str, list[str]] = _sources_doc["aliases"]
COMPANIES: list[str] = [s["company"] for s in SOURCES]
INR_UNIT: dict[str, str] = {s["company"]: s["inr_unit"] for s in SOURCES}

# ------------------------------------------------------------- retrieval config
_r = load_yaml("retrieval")

EXTRACTION = _r["extraction"]
TABLE_STRATEGY = EXTRACTION["table_strategy"]
MIN_MD_COVERAGE = float(EXTRACTION["min_md_coverage"])

CHUNKING = _r["chunking"]
CHUNK_CHARS = int(CHUNKING["target_chars"])
CHUNK_OVERLAP = int(CHUNKING["overlap_chars"])
TABLE_MAX_CHARS = int(CHUNKING["table_max_chars"])
MIN_CHUNK_CHARS = int(CHUNKING["min_chunk_chars"])

EMBED_MODELS: dict[str, dict] = _r["embedding"]["models"]
EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", _r["embedding"]["default"])

RERANKER = _r["reranker"]["path"]
RERANK_MAX_LENGTH = int(_r["reranker"]["max_length"])
RERANK_RAW_LOGITS = bool(_r["reranker"]["use_raw_logits"])

_ret = _r["retrieval"]
CAND_PER_BRANCH = int(_ret["candidates_per_branch"])
RRF_K = int(_ret["rrf_k"])
RERANK_PER_BRANCH = int(_ret["rerank_per_branch"])
RERANK_TOP = int(_ret["rerank_top"])
CONTEXT_TOP = int(_ret["context_top"])
CONTEXT_CHAR_BUDGET = int(_ret["context_char_budget"])
CONTEXT_CHUNK_CHARS = int(_ret["context_chunk_chars"])

BM25_K1 = float(_r["bm25"]["k1"])
BM25_B = float(_r["bm25"]["b"])


def emb_path(model: str) -> Path:
    return Path(str(EMB_NPY).format(model=model))


def available_embed_models() -> list[str]:
    got = [m for m in EMBED_MODELS if emb_path(m).exists()]
    return got or [EMBED_MODEL]
