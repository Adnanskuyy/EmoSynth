"""F1–F7 filter cascade (spec §6) — ordered, every drop logged, RESUMABLE.

F1 schema/length · F2 language · F3 intra-pool dedup (cos ≥ 0.95) ·
F4 test contamination (cos ≥ 0.90, drop) · F5 dev contamination (drop) ·
F6 emotion judge (glm-5.3, temp 0, different family from the generator) ·
F7 margin log (0.85–0.90 similarities logged, not dropped).

Resumability (learned the hard way — an overnight process death once cost a
full sweep): pool embeddings are cached by synthetic_id (npz), and every
judge verdict is appended to judge_verdicts.jsonl the moment it completes.
A crash loses at most in-flight work; on relaunch, cached embeddings and
verdicts are reused and only the remainder is computed. Judge *errors* are
not cached, so transient failures get retried on resume.
"""

from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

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


def parse_scene_json_like(text: str) -> dict:
    """Robust JSON extraction (shared shape with prompts.parse_scene_json)."""
    cleaned = re.sub(r"```(?:json)?|```", "", text).strip()
    try:
        obj = json.loads(cleaned)
    except Exception:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError(f"no JSON in judge reply: {text[:120]!r}")
        obj = json.loads(cleaned[start : end + 1])
    return obj if isinstance(obj, dict) else {}


def _judge_verdict(utterance: str, emotion: str, client) -> tuple[bool, str]:
    """Returns (pass, strongest_emotion). Judge failures raise (not cached)."""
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


def _load_pool_cache(path: Path) -> tuple[list[str], np.ndarray | None]:
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return [str(s) for s in z["ids"]], z["vecs"]
    return [], None


def _save_pool_cache(path: Path, ids: list[str], vecs: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=np.array(ids), vecs=vecs)


def _load_verdicts(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    v = json.loads(line)
                    out[v["synthetic_id"]] = v
    return out


def run_filters(
    records: list[dict], meld, cfg: dict, cache_dir: Path | None = None
) -> dict:
    """Run the cascade; returns accepted records + funnel + margins."""
    cache = Path(cache_dir) if cache_dir else None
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

    # Pool embeddings — cached by synthetic_id; embed only new records.
    pool_cache = cache / "pool_e5.npz" if cache else None
    cached_ids: list[str] = []
    cached_vecs: np.ndarray | None = None
    if pool_cache:
        cached_ids, cached_vecs = _load_pool_cache(pool_cache)
    have = {sid: i for i, sid in enumerate(cached_ids)}
    missing = [r for r in f2_pass if r["synthetic_id"] not in have]
    if missing or cached_vecs is None:
        if missing:
            new_vecs = embed([r["utterance"] for r in missing])
            if cached_vecs is None:
                cached_ids, cached_vecs = [], new_vecs
            else:
                cached_vecs = np.vstack([cached_vecs, new_vecs])
            cached_ids += [r["synthetic_id"] for r in missing]
        if pool_cache:
            _save_pool_cache(pool_cache, cached_ids, cached_vecs)
    have = {sid: i for i, sid in enumerate(cached_ids)}
    pool_vecs = np.stack([cached_vecs[have[r["synthetic_id"]]] for r in f2_pass])

    # Reference splits — cached separately (fixed text sets).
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

    # F6 — glm-5.3 judge, incrementally persisted verdicts
    stage = "F6_judge"
    verdict_path = cache / "judge_verdicts.jsonl" if cache else None
    verdicts: dict[str, dict] = _load_verdicts(verdict_path) if verdict_path else {}
    client, judge_sid = make_client()
    write_lock = threading.Lock()

    def judge_one(r: dict) -> tuple[dict, bool, str, bool]:
        try:
            ok, strongest = _judge_verdict(r["utterance"], r["target_emotion"], client)
            return r, ok, strongest, True
        except Exception:
            return r, False, "judge_error", False

    todo = [r for r in pre_judge if r["synthetic_id"] not in verdicts]
    with ThreadPoolExecutor(max_workers=6) as pool_exec:
        futures = [pool_exec.submit(judge_one, r) for r in todo]
        for fut in as_completed(futures):
            r, ok, strongest, computed = fut.result()
            if computed and verdict_path:
                record_v = {
                    "synthetic_id": r["synthetic_id"],
                    "ok": ok,
                    "strongest_emotion": strongest,
                }
                verdicts[r["synthetic_id"]] = record_v
                with write_lock:
                    with verdict_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(record_v, ensure_ascii=False) + "\n")

    accepted = [
        r for r in pre_judge if verdicts.get(r["synthetic_id"], {}).get("ok")
    ]
    for r in pre_judge:
        stage_key = stage + ("_pass" if verdicts.get(r["synthetic_id"], {}).get("ok") else "_drop")
        count(stage_key, r["target_emotion"])

    return {
        "accepted": accepted,
        "funnel": funnel,
        "margins": margins,
        "judge": {"model": JUDGE_MODEL, "session_id": judge_sid},
    }
