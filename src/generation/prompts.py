"""Spec §5 generation prompt: labeled by construction, never by labeling."""

from __future__ import annotations

import hashlib
import json
import random
import re

TARGET_CLASSES = ("fear", "disgust", "sadness")

SYSTEM = (
    "You write short dialogue scenes in the style of the TV show Friends, "
    "in casual spoken American English. You always reply with a single JSON "
    "object and nothing else — no markdown fences, no commentary."
)


def sample_few_shot(train_df, emotion: str, n: int = 3, seed: int = 42) -> list[dict]:
    """Fixed-seed sample of real train-split utterances of the target class."""
    pool = train_df[train_df["emotion"] == emotion]
    if len(pool) == 0:
        raise ValueError(f"no train examples for {emotion}")
    rows = pool.sample(n=min(n, len(pool)), random_state=seed)
    return [
        {
            "source_id": f"train:{r.dialogue_id}:{r.utterance_id}",
            "utterance": r.utterance,
        }
        for r in rows.itertuples()
    ]


def build_prompt(emotion: str, few_shot: list[dict]) -> tuple[str, str, list[str]]:
    """Returns (user_prompt, prompt_hash, few_shot_source_ids)."""
    examples = "\n".join(
        f'{i + 1}. "{ex["utterance"]}"' for i, ex in enumerate(few_shot)
    )
    user = (
        f"Write a short exchange in the style of a Friends scene (3 turns). "
        f"The FINAL utterance must be spoken by the second character and must "
        f"express {emotion.upper()} — the emotion should be readable from the "
        f"words themselves, not stage directions. Final utterance: 4–15 words, "
        f"casual spoken American English.\n\n"
        f"Example utterances that express {emotion}:\n{examples}\n\n"
        f"Reply with exactly this JSON schema:\n"
        f'{{"scene": "<the 3-turn dialogue>", "utterance": "<the final utterance only>"}}'
    )
    prompt_hash = "sha256:" + hashlib.sha256((SYSTEM + "\n" + user).encode()).hexdigest()
    source_ids = [ex["source_id"] for ex in few_shot]
    return user, prompt_hash, source_ids


def parse_scene_json(text: str) -> dict:
    """Robust JSON extraction from a model reply (fences, prose, reasoning)."""
    cleaned = re.sub(r"```(?:json)?|```", "", text).strip()
    try:
        obj = json.loads(cleaned)
    except Exception:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError(f"no JSON object in reply: {text[:120]!r}")
        obj = json.loads(cleaned[start : end + 1])
    if not isinstance(obj, dict) or "scene" not in obj or "utterance" not in obj:
        raise ValueError(
            f"missing scene/utterance keys: {list(obj) if isinstance(obj, dict) else type(obj)}"
        )
    return obj
