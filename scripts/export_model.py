"""Train and export the deployment checkpoint — the guardrail winner (arm 3:
MELD train + D3 filtered synthetic), best-dev seed.

The exported checkpoint corresponds exactly to this run's reported numbers
(the arms matrix was bit-reproducible across two full passes).

Usage:
  uv run scripts/export_model.py            # auto-picks best-dev seed of arm 3
  uv run scripts/export_model.py --seed 42  # force a seed
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.meld import LABEL2ID, load_split  # noqa: E402
from src.training.loop import train_seed  # noqa: E402

OUT_DIR = ROOT / "models" / "arm3"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.seed is None:
        devs = {}
        for seed in (42, 43, 44):
            path = ROOT / "evaluation" / "results" / f"arm3_seed{seed}.json"
            devs[seed] = json.loads(path.read_text())["dev_macro_f1_best"]
        seed = max(devs, key=devs.get)
        print(
            "[export] arm3 dev macro-F1 per seed: "
            + ", ".join(f"{s}={v:.4f}" for s, v in devs.items())
            + f" -> picking seed {seed}"
        )
    else:
        seed = args.seed

    model_cfg = json.loads((ROOT / "config" / "model.json").read_text())
    train_cfg = json.loads((ROOT / "config" / "train.json").read_text())

    train_df = load_split(ROOT / "data" / "meld" / "raw", "train")
    dev_df = load_split(ROOT / "data" / "meld" / "raw", "dev")
    test_df = load_split(ROOT / "data" / "meld" / "raw", "test")

    synth = [
        json.loads(line)
        for line in (ROOT / "data" / "synthetic" / "doses" / "d3.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    synth_df = pd.DataFrame(
        {
            "utterance": [r["utterance"] for r in synth],
            "emotion": [r["target_emotion"] for r in synth],
            "label": [LABEL2ID[r["target_emotion"]] for r in synth],
            "speaker": ["synthetic"] * len(synth),
            "dialogue_id": [-1] * len(synth),
            "utterance_id": [-1] * len(synth),
        }
    )
    mixed = pd.concat([train_df, synth_df], ignore_index=True)
    print(
        f"[export] arm 3 recipe: {len(mixed)} train = "
        f"{len(train_df)} MELD + {len(synth)} D3 synthetic"
    )

    rec = train_seed(
        model_cfg, train_cfg, mixed, dev_df, test_df, seed,
        model_cfg["label_order"], save_dir=OUT_DIR,
    )
    t = rec["test"]
    print(
        f"[export] seed {seed}: wF1={t['weighted_f1']:.4f} mF1={t['macro_f1']:.4f} "
        f"fear={t['f1_fear']:.3f} disgust={t['f1_disgust']:.3f} sadness={t['f1_sadness']:.3f}"
    )
    print(f"[export] checkpoint + tokenizer -> {OUT_DIR}")


if __name__ == "__main__":
    main()
