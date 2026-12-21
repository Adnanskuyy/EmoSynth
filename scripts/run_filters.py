"""Run the F1–F7 cascade over the manifest and build dose subsets.

Usage:
  uv run scripts/run_filters.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.meld import load_split  # noqa: E402
from src.filters import run_filters  # noqa: E402
from src.generation import load_existing  # noqa: E402

MANIFEST = ROOT / "data" / "synthetic" / "manifest.jsonl"


def main() -> None:
    records = list(load_existing(MANIFEST).values())
    if not records:
        raise SystemExit(f"no records in {MANIFEST} — run generate_pool.py first")
    print(f"[filters] {len(records)} raw records")

    cfg = json.loads((ROOT / "config" / "filters.json").read_text())
    doses = json.loads((ROOT / "config" / "doses.json").read_text())

    meld = {
        "dev": load_split(ROOT / "data" / "meld" / "raw", "dev"),
        "test": load_split(ROOT / "data" / "meld" / "raw", "test"),
    }

    result = run_filters(
        records, meld, cfg, cache_dir=ROOT / "data" / "synthetic" / "cache"
    )

    out_dir = ROOT / "data" / "synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "accepted.jsonl").open("w", encoding="utf-8") as fh:
        for r in result["accepted"]:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[filters] accepted: {len(result['accepted'])} / {len(records)}")

    # Nested dose subsets: first-N per class by synthetic_id order.
    dose_dir = out_dir / "doses"
    dose_dir.mkdir(parents=True, exist_ok=True)
    for dose_name in ("D1", "D2", "D3"):
        per_class = doses[dose_name]
        kept = []
        for emotion, n in per_class.items():
            if emotion == "total":
                continue
            subset = [
                r for r in result["accepted"] if r["target_emotion"] == emotion
            ]
            subset.sort(key=lambda r: r["synthetic_id"])
            kept += subset[:n]
            if len(subset) < n:
                print(
                    f"[filters] WARNING {dose_name}.{emotion}: only {len(subset)} "
                    f"accepted, target {n} — top up generation"
                )
        path = dose_dir / f"{dose_name.lower()}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for r in kept:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[filters] {dose_name}: {len(kept)} examples -> {path}")

    # Funnel report
    filt_dir = ROOT / "evaluation" / "filters"
    filt_dir.mkdir(parents=True, exist_ok=True)
    funnel_df = pd.DataFrame(result["funnel"]).fillna(0).astype(int)
    funnel_df.to_csv(filt_dir / "funnel.csv")
    with (filt_dir / "report.md").open("w", encoding="utf-8") as fh:
        fh.write("# Filter funnel — F1..F6\n\n")
        fh.write(f"- Judge: {result['judge']['model']} (session {result['judge']['session_id']})\n")
        fh.write(f"- Generator: {records[0]['generator']}\n\n")
        fh.write(funnel_df.to_markdown())
        fh.write("\n\n## F7 margin log (0.85–0.90, logged not dropped)\n\n")
        for m in result["margins"]:
            fh.write(f"- {m['synthetic_id']} vs {m['vs']}: {m['cosine']}\n")
    print(funnel_df.to_string())
    print(f"[filters] report -> {filt_dir / 'report.md'}")


if __name__ == "__main__":
    main()
