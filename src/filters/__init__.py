"""Phase 1 (Dec 24–31): F1–F7 cascade (cascade.py) + e5 embeddings
(embeddings.py). Judge = glm-5.3 (different family from the generator)."""

from .cascade import run_filters
from .embeddings import embed

__all__ = ["run_filters", "embed"]
