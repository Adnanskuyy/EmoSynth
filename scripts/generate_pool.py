"""Generate the raw synthetic pool (spec §5) via the opencode-go relay.

Overproduces ~2x the D3 accepted target to survive filter attrition.
Resumable: existing manifest lines are counted and skipped.

Usage:
  uv run scripts/generate_pool.py                  # full pool (~4.9k raw calls)
  uv run scripts/generate_pool.py --per-class 2    # smoke: 2 per target class
  uv run scripts/generate_pool.py --per-class 1072 # top-up a specific class
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.meld import load_split  # noqa: E402
from src.generation import (  # noqa: E402
    SYSTEM, TARGET_CLASSES, append, build_prompt, chat, load_existing,
    make_client, next_index, now_iso, parse_scene_json, sample_few_shot,
)

GENERATOR = "deepseek-v4.1-flash"

MANIFEST = ROOT / "data" / "synthetic" / "manifest.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--per-class", type=int, default=None,
        help="raw target per class; default = 2x D3 dose per config/doses.json",
    )
    ap.add_argument(
        "--topup", default=None,
        help="per-class raw targets, e.g. 'disgust=1500,sadness=4200' "
             "(overrides --per-class; unlisted classes are left alone)",
    )
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    doses = json.loads((ROOT / "config" / "doses.json").read_text())
    classes = list(doses["target_classes"])
    if args.topup:
        raw = {}
        for part in args.topup.split(","):
            name, _, value = part.partition("=")
            raw[name.strip()] = int(value)
        unknown = set(raw) - set(classes)
        if unknown:
            raise SystemExit(f"unknown target classes: {sorted(unknown)}")
    elif args.per_class is None:
        raw = {c: doses["D3"][c] * 2 for c in classes}
    else:
        raw = {c: args.per_class for c in classes}

    train_df = load_split(ROOT / "data" / "meld" / "raw", "train")
    few_shot = {c: sample_few_shot(train_df, c) for c in doses["target_classes"]}

    existing = load_existing(MANIFEST)
    client, session_id = make_client()
    print(f"[gen] relay session {session_id} | generator {GENERATOR}")

    write_lock = threading.Lock()
    counters = {c: next_index(existing, c) for c in doses["target_classes"]}
    done = {"ok": 0, "fail": 0}
    failures: list[str] = []

    def make_one(emotion: str) -> None:
        user, prompt_hash, source_ids = build_prompt(emotion, few_shot[emotion])
        try:
            reply = chat(
                client, GENERATOR, SYSTEM, user,
                max_tokens=4096, temperature=0.9,
            )
            obj = parse_scene_json(reply)
        except Exception as exc:
            with write_lock:
                done["fail"] += 1
                failures.append(f"{type(exc).__name__}: {str(exc)[:160]}")
            return
        with write_lock:
            sid = f"syn-{emotion}-{counters[emotion]:06d}"
            counters[emotion] += 1
            append(
                MANIFEST,
                {
                    "synthetic_id": sid,
                    "target_emotion": emotion,
                    "scene": str(obj["scene"]).strip(),
                    "utterance": str(obj["utterance"]).strip(),
                    "few_shot_source_ids": source_ids,
                    "generator": f"{GENERATOR}@opencode-go-relay",
                    "session_id": session_id,
                    "prompt_hash": prompt_hash,
                    "created_at": now_iso(),
                },
            )
            done["ok"] += 1
            total = sum(counters.values())
            if done["ok"] % 50 == 0:
                print(f"[gen] {done['ok']} ok / {done['fail']} failed")

    tasks = []
    for emotion, target in raw.items():
        have = sum(1 for k in existing if k.startswith(f"syn-{emotion}-"))
        need = max(0, target - have)
        print(f"[gen] {emotion}: have {have}, generating {need}")
        tasks += [(emotion, i) for i in range(need)]

    with ThreadPoolExecutor(max_workers=args.workers) as pool_exec:
        futures = [pool_exec.submit(make_one, e) for e, _ in tasks]
        for f in as_completed(futures):
            f.result()

    print(f"[gen] done: {done['ok']} accepted-to-manifest, {done['fail']} failed calls")
    for f in failures[:5]:
        print(f"  fail: {f}")


if __name__ == "__main__":
    main()
