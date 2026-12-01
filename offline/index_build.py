"""Stage 3 - build the dense index (BM25 is built in-memory at load time).

Usage:  python src/index_build.py [bge-m3|qwen3-0.6b]
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):          # allow `python offline/ingest.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json
import sys
import time
from pathlib import Path

import numpy as np

from offline import embedder
from offline.settings import CHUNKS_JSONL, EMBED_MODEL, EMBED_MODELS, emb_path


def build(model_name: str) -> None:
    chunks = [json.loads(l) for l in open(CHUNKS_JSONL)]
    texts = [c["embed_text"] for c in chunks]
    print(f"[index] {len(texts)} chunks with '{model_name}' ({EMBED_MODELS[model_name]['path']})")
    t0 = time.time()
    vecs = embedder.encode(model_name, texts, is_query=False, batch_size=24, show=True)
    dt = time.time() - t0
    out = emb_path(model_name)
    np.save(out, vecs)
    print(f"[index] {vecs.shape} in {dt:.1f}s ({len(texts)/dt:.1f} chunks/s) -> {out}")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else EMBED_MODEL)
