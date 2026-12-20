"""F1–F7 filter cascade (spec §6) — ordered, every drop logged.

F1 schema/length · F2 language · F3 intra-pool dedup (cos ≥ 0.95) ·
F4 test contamination (cos ≥ 0.90, drop) · F5 dev contamination (drop) ·
F6 emotion judge (glm-5.3, temp 0, different family from the generator) ·
F7 margin log (0.85–0.90 similarities logged, not dropped).
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..generation.prompts import parse_scene_json  # noqa: F401 (shared helper)
from ..generation.relay import chat, make_client
from .embeddings import embed, embed_cached

JUDGE_MODEL = "glm-5.3"

JUDGE_SYSTEM = (
    "You are a strict annotation judge for emotion in dialogue. You always "
    "reply with a single JSON object and nothing else."
)

ALL_EMOTIONS = ("anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise")


def _judge_prompt(utterance: str, emotion: str) -> str:
    return (
        f'Utterance: "{utterance}"\n\n'
        f"Read alone, with no other context: does this utterance clearly express "
        f"{emotion}? Reply with exactly this JSON:\n"
        f'{{"reads_as_emotion": true, "strongest_emotion": "one of: '
        f'{", ".join(ALL_EMOTIONS)}"}}\n'
        f"(use true/false for reads_as_emotion)"
    )


def _judge_verdict(utterance: str, emotion: str, client) -> tuple[bool, str]:
    """Returns (pass, strongest_emotion). Judge failures fail OPEN (rejected)."""
    reply = chat(
        client,
        JUDGE_MODEL,
        JUDGE_SYSTEM,
        _judge_prompt(utterance, emotion),
        max_tokens=1024,
        temperature=0.0,
    )
    verdict = parse_scene_json_like(reply)
    strongest = str(verdict.get("strongest_emotion", "")).lower()
    reads = verdict.get("reads_as_emotion") is True
    return reads and strongest == emotion, strongest


def parse_scene_json_like(text: str) -> dict:
    """Robust JSON extraction (shared shape with prompts.parse_scene_json)."""
    import json

    cleaned = re.sub(r"```(?:json)?|```", "", text).strip()
    try:
        obj = json.loads(cleaned)
    except Exception:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError(f"no JSON in judge reply: {text[:120]!r}")
        obj = json.loads(cleaned[start : end + 1])
    return obj if isinstance(obj, dict) else {}


def _f1_length_ok(record: dict) -> bool:
    words = record["utterance"].split()
    return 4 <= len(words) <= 25 and bool(record.get("scene", "").strip())


def _f2_english_ok(utterance: str) -> bool:
    from langdetect import DetectorFactory, detect

    DetectorFactory.seed = 0
    try:
        return detect(utterance) == "en"
    except Exception:
        return False


def run_filters(records: list[dict], meld, cfg: dict) -> dict:
    """Run the cascade; returns a results dict with accepted records + funnel."""
    thresholds = cfg
    funnel: dict[str, dict[str, int]] = {}

    def count(stage: str, emotion: str) -> None:
        funnel.setdefault(stage, {})
        funnel[stage][emotion] = funnel[stage].get(emotion, 0) + 1

    for r in records:
        count("generated", r["target_emotion"])

    # F1 — schema/length
    stage = "F1_length"
    survivors = []
    for r in records:
        if _f1_length_ok(r):
            survivors.append(r)
        else:
            count(stage + "_drop", r["target_emotion"])
    for r in survivors:
        count(stage + "_pass", r["target_emotion"])

    # F2 — English
    stage = "F2_english"
    f2_pass = []
    for r in survivors:
        if _f2_english_ok(r["utterance"]):
            f2_pass.append(r)
        else:
            count(stage + "_drop", r["target_emotion"])
    for r in f2_pass:
        count(stage + "_pass", r["target_emotion"])

    # Embeddings for survivors + reference splits (test/dev cached on disk)
    pool_vecs = embed([r["utterance"] for r in f2_pass])
    test_vecs = embed_cached("test_e5", meld["test"]["utterance"].tolist())
    dev_vecs = embed_cached("dev_e5", meld["dev"]["utterance"].tolist())

    # F3 — intra-pool dedup (greedy, in synthetic_id order)
    stage = "F3_dedup"
    kept_idx: list[int] = []
    kept_vecs = np.zeros((0, pool_vecs.shape[1]), dtype=np.float32)
    for i, r in enumerate(f2_pass):
        if kept_vecs.shape[0]:
            sim = float((pool_vecs[i] @ kept_vecs.T).max())
            if sim >= thresholds["intra_pool_dedup_cosine"]:
                count(stage + "_drop", r["target_emotion"])
                continue
        kept_idx.append(i)
        kept_vecs = np.vstack([kept_vecs, pool_vecs[i]])
    for i in kept_idx:
        count(stage + "_pass", f2_pass[i]["target_emotion"])
    pool = [f2_pass[i] for i in kept_idx]
    pool_mat = pool_vecs[kept_idx]

    # F4/F5 — contamination screens (+ F7 margin log)
    margins: list[dict] = []
    stage = "F4_test_contam"
    f4_pass_idx = []
    for i, r in enumerate(pool):
        sims = pool_mat[i] @ test_vecs.T
        top = float(sims.max())
        if top >= thresholds["test_contamination_cosine"]:
            count(stage + "_drop", r["target_emotion"])
        else:
            f4_pass_idx.append(i)
            if top >= thresholds["margin_log_band"][0]:
                margins.append(
                    {"synthetic_id": r["synthetic_id"], "vs": "test",
                     "cosine": round(top, 4)}
                )
    for i in f4_pass_idx:
        count(stage + "_pass", pool[i]["target_emotion"])

    stage = "F5_dev_contam"
    f5_pass_idx = []
    for i in f4_pass_idx:
        sims = pool_mat[i] @ dev_vecs.T
        top = float(sims.max())
        if top >= thresholds["dev_contamination_cosine"]:
            count(stage + "_drop", pool[i]["target_emotion"])
        else:
            f5_pass_idx.append(i)
            if top >= thresholds["margin_log_band"][0]:
                margins.append(
                    {"synthetic_id": pool[i]["synthetic_id"], "vs": "dev",
                     "cosine": round(top, 4)}
                )
    for i in f5_pass_idx:
        count(stage + "_pass", pool[i]["target_emotion"])
    pre_judge = [pool[i] for i in f5_pass_idx]

    # F6 — glm-5.3 judge (threaded; one client, stable session)
    stage = "F6_judge"
    client, judge_sid = make_client()

    def judge_one(r: dict) -> tuple[dict, bool, str]:
        try:
            ok, strongest = _judge_verdict(r["utterance"], r["target_emotion"], client)
        except Exception:
            return r, False, "judge_error"
        return r, ok, strongest

    accepted = []
    with ThreadPoolExecutor(max_workers=6) as pool_exec:
        for r, ok, why in pool_exec.map(judge_one, pre_judge):
            if ok:
                accepted.append(r)
                count(stage + "_pass", r["target_emotion"])
            else:
                count(stage + "_drop", r["target_emotion"])

    return {
        "accepted": accepted,
        "funnel": funnel,
        "margins": margins,
        "judge": {"model": JUDGE_MODEL, "session_id": judge_sid},
    }
