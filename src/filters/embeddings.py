"""multilingual-e5 embeddings via fastembed (InternAI stack), L2-normalized.

Model: intfloat/multilingual-e5-LARGE — fastembed 0.8.0 ships large only
(base is unavailable in this library). Documented deviation from spec §6
("multilingual-e5-base"); the model identity is logged in the filter
report either way, and thresholds are unchanged.

CPU embedding of the fixed test/dev splits (~3.7k texts) takes 10+ minutes,
so those vectors are cached on disk after first compute. Pool vectors are
always computed fresh (the pool grows between runs).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

# e5 models expect a short instruction prefix; symmetric similarity → passage.
_PREFIX = "passage: "

MODEL_NAME = "intfloat/multilingual-e5-large"

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "data" / "synthetic" / "cache"

_model: TextEmbedding | None = None


def embed(texts: list[str]) -> np.ndarray:
    global _model
    if _model is None:
        _model = TextEmbedding(model_name=MODEL_NAME)
    vectors = np.asarray(
        list(_model.embed([_PREFIX + t for t in texts])), dtype=np.float32
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
    return vectors


def embed_cached(key: str, texts: list[str]) -> np.ndarray:
    """Disk-cached embedding for FIXED text sets (test/dev splits)."""
    path = CACHE_DIR / f"{key}.npy"
    if path.exists():
        return np.load(path)
    vectors = embed(texts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors
