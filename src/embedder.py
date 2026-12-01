"""Dense embeddings (local, GPU) + cross-encoder reranking.

Retrieval is deliberately 100% local: no embedding API is called at query time,
so the system keeps working when an API is rate-limited, and the index is
reproducible bit-for-bit.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import EMBED_MODELS, RERANKER  # noqa: E402

_cache: dict[str, object] = {}


def _device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_encoder(name: str):
    key = f"enc::{name}"
    if key not in _cache:
        from sentence_transformers import SentenceTransformer
        spec = EMBED_MODELS[name]
        _cache[key] = SentenceTransformer(spec["path"], device=_device())
    return _cache[key]


def encode(name: str, texts: list[str], is_query: bool = False, batch_size: int = 16,
           show: bool = False) -> np.ndarray:
    spec = EMBED_MODELS[name]
    prefix = spec["query_prefix"] if is_query else spec["doc_prefix"]
    model = get_encoder(name)
    payload = [prefix + t for t in texts] if prefix else texts
    vecs = model.encode(
        payload,
        batch_size=batch_size,
        normalize_embeddings=True,       # cosine == dot product downstream
        show_progress_bar=show,
        convert_to_numpy=True,
    )
    return np.asarray(vecs, dtype=np.float32)


def get_reranker():
    if "rr" not in _cache:
        from sentence_transformers import CrossEncoder
        _cache["rr"] = CrossEncoder(RERANKER, device=_device(), max_length=1024)
    return _cache["rr"]


def rerank(query: str, texts: list[str], batch_size: int = 16) -> np.ndarray:
    """Raw cross-encoder logits (higher = more relevant). Not squashed, because
    the absolute value is the abstention signal.

    NOTE: `activation_fn=None` does NOT mean "no activation" - it means "use the
    model's configured default", which for bge-reranker-v2-m3 is a sigmoid. That
    squashes everything into (0, 1): measured on one pair, a relevant passage
    scored 0.3196 and an irrelevant one 0.0000, so ranking still worked but any
    threshold expressed in logits could never fire. `Identity` gives the real
    logits, where the same pairs score -0.76 and -10.85 - a usable margin.
    """
    if not texts:
        return np.zeros(0, dtype=np.float32)
    import torch
    ce = get_reranker()
    scores = ce.predict([(query, t) for t in texts], batch_size=batch_size,
                        show_progress_bar=False, activation_fn=torch.nn.Identity())
    return np.asarray(scores, dtype=np.float32).ravel()
