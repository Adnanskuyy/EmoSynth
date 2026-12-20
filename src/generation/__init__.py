"""Phase 1 (Dec 24–31): relay client (relay.py), spec §5 prompt builder
(prompts.py), resumable manifest writer (manifest.py)."""

from .relay import chat, make_client
from .prompts import (
    SYSTEM, TARGET_CLASSES, build_prompt, parse_scene_json, sample_few_shot,
)
from .manifest import append, load_existing, next_index, now_iso

__all__ = [
    "SYSTEM", "chat", "make_client",
    "TARGET_CLASSES", "build_prompt", "parse_scene_json", "sample_few_shot",
    "append", "load_existing", "next_index", "now_iso",
]
