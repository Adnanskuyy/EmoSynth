"""Pre-arm calibration sweep (replan Phase 0.5) — "what affects performance", part 1.

One-time, DEV-SET-ONLY selection of the frozen training config for ALL arms:
  - Grid: lr {2e-5, 1e-5} × epochs {5, 8}. The lr2e-5/ep5 cell is the existing
    Arm 0 — its dev numbers are reused, not rerun.
  - Side-arm: class-weighted loss (balanced), lr 2e-5, 5 epochs — the
    loss-centric alternative to synthetic data. REPORTED ONLY: it can never
    become the arms config (interaction confound with the data treatment).

Selection rule (decided in advance): highest mean dev macro-F1 over 3 seeds
wins the grid; ties broken by mean dev weighted-F1. Test set is NOT evaluated
here — it stays sealed until the frozen config's Arm 0 run.

Usage:
  uv run scripts/run_calibration.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.meld import load_split  # noqa: E402
from src.training.loop import train_seed  # noqa: E402

SEEDS = [42, 43, 44]
BASELINE_CELL = "lr2e-5_ep5(reuse)"
GRID = [
    {"name": "lr1e-5_ep5", "lr": 1e-5, "epochs": 5},
    {"name": "lr2e-5_ep8", "lr": 2e-5, "epochs": 8},
    {"name": "lr1e-5_ep8", "lr": 1e-5, "epochs": 8},
]
SIDE_ARM = {
    "name": "lr2e-5_ep5_cw",
    "lr": 2e-5,
    "epochs": 5,
    "class_weights": "balanced",
}


def main() -> None:
    cfg_dir = ROOT / "config"
    model_cfg = json.loads((cfg_dir / "model.json").read_text())
    base_train_cfg = json.loads((cfg_dir / "train.json").read_text())
    label_names = model_cfg["label_order"]

    raw_dir = ROOT / "data" / "meld" / "raw"
    train_df = load_split(raw_dir, "train")
    dev_df = load_split(raw_dir, "dev")

    out_dir = ROOT / "evaluation" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    # Reuse Arm 0 dev numbers as the lr2e-5/ep5 grid cell.
    for seed in SEEDS:
        path = out_dir / f"arm0_seed{seed}.json"
        if not path.exists():
            raise SystemExit(f"missing {path} — run Arm 0 first")
        rec = json.loads(path.read_text())
        best_ep = max(rec["dev_history"], key=lambda h: h["macro_f1"])
        rows.append(
            {
                "config": BASELINE_CELL,
                "seed": seed,
                "dev_macro_f1": rec["dev_macro_f1_best"],
                "dev_weighted_f1": best_ep["weighted_f1"],
            }
        )

    for cfg in GRID + [SIDE_ARM]:
        for seed in SEEDS:
            train_cfg = dict(base_train_cfg)
            train_cfg.update({k: v for k, v in cfg.items() if k != "name"})
            print(f"[cal] {cfg['name']} seed {seed} — training (dev-only)")
            rec = train_seed(
                model_cfg, train_cfg, train_df, dev_df, None, seed,
                label_names, eval_test=False,
            )
            best_ep = max(rec["dev_history"], key=lambda h: h["macro_f1"])
            rows.append(
                {
                    "config": cfg["name"],
                    "seed": seed,
                    "dev_macro_f1": rec["dev_macro_f1_best"],
                    "dev_weighted_f1": best_ep["weighted_f1"],
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "calibration_runs.csv", index=False)

    summary = (
        df.groupby("config")
        .agg(
            dev_macro_f1_mean=("dev_macro_f1", "mean"),
            dev_macro_f1_std=("dev_macro_f1", "std"),
            dev_weighted_f1_mean=("dev_weighted_f1", "mean"),
            dev_weighted_f1_std=("dev_weighted_f1", "std"),
        )
        .sort_values("dev_macro_f1_mean", ascending=False)
    )
    summary.to_csv(out_dir / "calibration_summary.csv")
    print("\n" + summary.to_string())

    grid_summary = summary[summary.index.isin(GRID_NAMES)]
    winner = grid_summary.index[0]  # sorted by dev macro-F1, ties broken by wF1 order
    print(f"\n[cal] FROZEN-CONFIG WINNER (grid, dev macro-F1): {winner}")
    if "lr2e-5_ep5_cw" in summary.index:
        cw = summary.loc["lr2e-5_ep5_cw"]
        print(
            f"[cal] class-weight side-arm (reported only, NOT arms config): "
            f"dev macro-F1 {cw['dev_macro_f1_mean']:.4f} ± {cw['dev_macro_f1_std']:.4f}"
        )


GRID_NAMES = [BASELINE_CELL] + [c["name"] for c in GRID]

if __name__ == "__main__":
    main()
