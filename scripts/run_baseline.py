"""Arm 0 — baseline rebuild (spec §4): MELD train only, 3 seeds.

Usage:
  uv run scripts/run_baseline.py            # full Arm 0 (3 seeds)
  uv run scripts/run_baseline.py --smoke    # tiny end-to-end smoke test
  uv run scripts/run_baseline.py --seeds 42 # single seed
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.meld import load_split, verify  # noqa: E402
from src.training.loop import train_seed  # noqa: E402


def stratified_sample(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Per-class proportional sample that keeps ALL columns.

    Uses groupby().sample (not apply — pandas ≥3 drops the group-key column
    from apply results, which silently loses the label column).
    """
    if len(df) <= n:
        return df
    return df.groupby("label", group_keys=False).sample(frac=n / len(df), random_state=seed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny subset, 1 epoch")
    ap.add_argument("--seeds", default=None, help="comma-separated; default = train.json")
    ap.add_argument("--config-dir", default=str(ROOT / "config"))
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "meld" / "raw"))
    ap.add_argument("--out-dir", default=str(ROOT / "evaluation" / "results"))
    args = ap.parse_args()

    cfg_dir = Path(args.config_dir)
    model_cfg = json.loads((cfg_dir / "model.json").read_text())
    train_cfg = json.loads((cfg_dir / "train.json").read_text())
    label_names = model_cfg["label_order"]

    report = verify(Path(args.data_dir))
    print("[data] verified:", json.dumps({k: v["rows"] for k, v in report.items()}))

    train_df = load_split(Path(args.data_dir), "train")
    dev_df = load_split(Path(args.data_dir), "dev")
    test_df = load_split(Path(args.data_dir), "test")

    if args.smoke:
        train_df = stratified_sample(train_df, 400)
        dev_df = stratified_sample(dev_df, 150)
        test_df = stratified_sample(test_df, 150)
        print(f"[smoke] subsampled: {len(train_df)}/{len(dev_df)}/{len(test_df)}")

    seeds = (
        [int(s) for s in args.seeds.split(",")] if args.seeds else list(train_cfg["seeds"])
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = "_smoke" if args.smoke else "arm0"

    records = []
    for seed in seeds:
        print(
            f"[run] seed {seed} — training "
            f"({len(train_df)} train / {len(dev_df)} dev / {len(test_df)} test)"
        )
        rec = train_seed(
            model_cfg, train_cfg, train_df, dev_df, test_df, seed, label_names,
            smoke=args.smoke,
        )
        (out_dir / f"{prefix}_seed{seed}.json").write_text(json.dumps(rec, indent=2))
        t = rec["test"]
        print(
            f"[run] seed {seed} — best epoch {rec['best_epoch']} · "
            f"wF1={t['weighted_f1']:.4f} mF1={t['macro_f1']:.4f}"
        )
        records.append(rec)

    keys = ["weighted_f1", "macro_f1", "accuracy"] + [f"f1_{name}" for name in label_names]
    row: dict = {"arm": prefix, "n_seeds": len(records)}
    for key in keys:
        vals = [r["test"][key] for r in records]
        row[key] = float(np.mean(vals))
        row[f"{key}_std"] = float(np.std(vals))

    summary_path = out_dir / f"{prefix}_summary.csv"
    pd.DataFrame([row]).to_csv(summary_path, index=False)
    print(f"[done] summary -> {summary_path}")
    print(pd.DataFrame([row]).to_string(index=False))


if __name__ == "__main__":
    main()
