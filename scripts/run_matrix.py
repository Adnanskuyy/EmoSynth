"""Arms matrix (spec §7): arms 0–4 × 3 seeds, identical config, only training data varies.

Arm 0 (MELD train only) is REUSED from the existing arm0_seed*.json runs —
identical config + identical data, rerunning would be pure waste. Arms 1–4
train fresh, each touching test exactly once at the end (spec §8).

Arm 4 (the filter ablation): same D2 per-class counts (fear 268, disgust 271,
sadness 683) drawn from the F1-schema-passing pool in synthetic_id order —
same dose, same class mix, everything except the cascade beyond F1.

Resumable: every completed (arm, seed) run is persisted to matrix_runs.csv
immediately; relaunch skips done combos. The final table applies the
pre-registered adoption guardrail (spec §11): the default recipe is the arm
with the best macro-F1 among arms whose weighted-F1 ≥ baseline − 0.010; if no
augmented arm qualifies, the baseline stands and the negative result is
published verbatim.

Usage:
  uv run scripts/run_matrix.py           # full matrix (arms 1–4 fresh, arm 0 reused)
  uv run scripts/run_matrix.py --smoke   # tiny end-to-end check of the mixed-data path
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

from src.data.meld import LABEL2ID, load_split  # noqa: E402
from src.generation import load_existing  # noqa: E402
from src.training.loop import train_seed  # noqa: E402

SEEDS = [42, 43, 44]
RUNS_CSV = ROOT / "evaluation" / "results" / "matrix_runs.csv"
TABLE_CSV = ROOT / "evaluation" / "results" / "matrix_summary.csv"
MANIFEST = ROOT / "data" / "synthetic" / "manifest.jsonl"
DOSE_DIR = ROOT / "data" / "synthetic" / "doses"

# Arm 4 draws the SAME per-class counts as D2 from the pre-cascade pool.
D2_COUNTS = {"fear": 268, "disgust": 271, "sadness": 683}

METRIC_KEYS = [
    "weighted_f1", "macro_f1", "accuracy",
    "f1_anger", "f1_disgust", "f1_fear", "f1_joy",
    "f1_neutral", "f1_sadness", "f1_surprise",
]


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def f1_schema_pass(records: list[dict], lo: int = 4, hi: int = 25) -> list[dict]:
    return [
        r for r in records
        if lo <= len(r["utterance"].split()) <= hi and r.get("scene", "").strip()
    ]


def take_per_class(records: list[dict], counts: dict[str, int]) -> list[dict]:
    out: list[dict] = []
    for emotion, n in counts.items():
        subset = sorted(
            (r for r in records if r["target_emotion"] == emotion),
            key=lambda r: r["synthetic_id"],
        )
        out += subset[:n]
    return out


def synth_frame(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "utterance": [r["utterance"] for r in records],
            "emotion": [r["target_emotion"] for r in records],
            "label": [LABEL2ID[r["target_emotion"]] for r in records],
            "speaker": ["synthetic"] * len(records),
            "dialogue_id": [-1] * len(records),
            "utterance_id": [-1] * len(records),
        }
    )


def stratified_sample(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    if len(df) <= n:
        return df
    return df.groupby("label", group_keys=False).sample(frac=n / len(df), random_state=seed)


def persist(rows: dict[tuple[str, int], dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(list(rows.values())).to_csv(path, index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny subset, 1 epoch")
    args = ap.parse_args()

    cfg_dir = ROOT / "config"
    model_cfg = json.loads((cfg_dir / "model.json").read_text())
    train_cfg = json.loads((cfg_dir / "train.json").read_text())
    label_names = model_cfg["label_order"]

    raw_dir = ROOT / "data" / "meld" / "raw"
    train_df = load_split(raw_dir, "train")
    dev_df = load_split(raw_dir, "dev")
    test_df = load_split(raw_dir, "test")

    manifest_records = list(load_existing(MANIFEST).values())
    arms: dict[str, list[dict]] = {
        "arm1": read_jsonl(DOSE_DIR / "d1.jsonl"),
        "arm2": read_jsonl(DOSE_DIR / "d2.jsonl"),
        "arm3": read_jsonl(DOSE_DIR / "d3.jsonl"),
        "arm4": take_per_class(f1_schema_pass(manifest_records), D2_COUNTS),
    }
    for name, recs in arms.items():
        c = pd.Series([r["target_emotion"] for r in recs]).value_counts().to_dict()
        print(f"[matrix] {name}: {len(recs)} synthetic — {c}")

    # Smoke runs never touch the real resume file; one seed only.
    runs_csv = (
        RUNS_CSV if not args.smoke
        else ROOT / "evaluation" / "results" / "_smoke_matrix_runs.csv"
    )
    seeds_used = [42] if args.smoke else SEEDS

    # Resume state.
    rows: dict[tuple[str, int], dict] = {}
    if runs_csv.exists():
        old = pd.read_csv(runs_csv)
        for r in old.itertuples():
            row = {"arm": r.arm, "seed": int(r.seed)}
            row.update({k: float(getattr(r, k)) for k in METRIC_KEYS})
            rows[(r.arm, int(r.seed))] = row

    # Arm 0 reuse: identical config + data, test metrics already recorded.
    for seed in SEEDS:
        path = ROOT / "evaluation" / "results" / f"arm0_seed{seed}.json"
        if not path.exists():
            raise SystemExit(f"missing {path} — run Arm 0 first")
        if ("arm0", seed) in rows:
            continue
        rec = json.loads(path.read_text())
        row = {"arm": "arm0", "seed": seed}
        row.update({k: rec["test"][k] for k in METRIC_KEYS})
        rows[("arm0", seed)] = row
    persist(rows, runs_csv)
    print(f"[matrix] resuming with {len(rows)} completed runs on disk")

    if args.smoke:
        train_df = stratified_sample(train_df, 400)
        dev_df = stratified_sample(dev_df, 150)
        test_df = stratified_sample(test_df, 150)
        print(f"[smoke] subsampled MELD: {len(train_df)}/{len(dev_df)}/{len(test_df)}")

    todo = [
        (arm, seed)
        for arm in ("arm1", "arm2", "arm3", "arm4")
        for seed in seeds_used
        if (arm, seed) not in rows
    ]
    print(f"[matrix] {len(todo)} runs to go")

    for arm, seed in todo:
        mixed = pd.concat([train_df, synth_frame(arms[arm])], ignore_index=True)
        print(
            f"[matrix] {arm} seed {seed} — training "
            f"({len(mixed)} train = {len(train_df)} MELD + {len(arms[arm])} synth)"
        )
        rec = train_seed(
            model_cfg, train_cfg, mixed, dev_df, test_df, seed,
            label_names, smoke=args.smoke,
        )
        # Full per-run record (dev history + confusion matrix) for spec §10.
        out_json = ROOT / "evaluation" / "results" / f"{arm}_seed{seed}.json"
        out_json.write_text(json.dumps(rec, indent=2))
        row = {"arm": arm, "seed": seed}
        row.update({k: rec["test"][k] for k in METRIC_KEYS})
        rows[(arm, seed)] = row
        persist(rows, runs_csv)  # incremental — a crash loses at most one run
        t = rec["test"]
        print(
            f"[matrix] {arm} seed {seed} — wF1={t['weighted_f1']:.4f} "
            f"mF1={t['macro_f1']:.4f} fear={t['f1_fear']:.3f} "
            f"disgust={t['f1_disgust']:.3f} sadness={t['f1_sadness']:.3f}"
        )

    # ---- Results table (spec §10) ----
    df = pd.DataFrame(list(rows.values()))
    summary = df.groupby("arm").agg(["mean", "std"])[METRIC_KEYS]
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reindex(["arm0", "arm1", "arm2", "arm3", "arm4"])
    summary.to_csv(TABLE_CSV)
    print("\n===== RESULTS TABLE (mean ± std over 3 seeds) =====")
    for arm, r in summary.iterrows():
        print(
            f"{arm}: wF1={r['weighted_f1_mean']:.4f}±{r['weighted_f1_std']:.4f} "
            f"mF1={r['macro_f1_mean']:.4f}±{r['macro_f1_std']:.4f} "
            f"fear={r['f1_fear_mean']:.3f} disgust={r['f1_disgust_mean']:.3f} "
            f"sadness={r['f1_sadness_mean']:.3f}"
        )

    # ---- Adoption guardrail (spec §11, pre-registered) ----
    baseline_w = float(summary.loc["arm0", "weighted_f1_mean"])
    eligible = [
        a for a in ("arm1", "arm2", "arm3", "arm4")
        if float(summary.loc[a, "weighted_f1_mean"]) >= baseline_w - 0.010
    ]
    print(f"\n[guardrail] baseline wF1={baseline_w:.4f}, eligibility floor={baseline_w - 0.010:.4f}")
    if not eligible:
        print("[guardrail] NO augmented arm qualifies — the baseline stands. "
              "Negative result, published verbatim.")
    else:
        winner = max(eligible, key=lambda a: float(summary.loc[a, "macro_f1_mean"]))
        print(f"[guardrail] DEFAULT RECIPE → {winner} "
              f"(best macro-F1 {summary.loc[winner, 'macro_f1_mean']:.4f} among eligible arms)")
    print(f"[matrix] table -> {TABLE_CSV}")


if __name__ == "__main__":
    main()
