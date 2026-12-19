"""MELD loaders.

Official splits (Poria et al. 2019, arxiv.org/abs/1810.02508) — never re-split.
Expected row/class counts are hard-coded from the paper's Table 4 so any wrong
or corrupted CSV fails loudly instead of silently poisoning an arm.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Alphabetical — this is the label order used for every classification head.
LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}

# Ground truth (spec §2): rows + per-class counts per split.
EXPECTED = {
    "train": {
        "rows": 9989,
        "anger": 1109, "disgust": 271, "fear": 268, "joy": 1743,
        "neutral": 4710, "sadness": 683, "surprise": 1205,
    },
    "dev": {
        "rows": 1109,
        "anger": 153, "disgust": 22, "fear": 40, "joy": 163,
        "neutral": 470, "sadness": 111, "surprise": 150,
    },
    "test": {
        "rows": 2610,
        "anger": 345, "disgust": 68, "fear": 50, "joy": 402,
        "neutral": 1256, "sadness": 208, "surprise": 281,
    },
}


def load_split(raw_dir: Path, split: str) -> pd.DataFrame:
    """Load one MELD split into a standardized frame."""
    path = Path(raw_dir) / f"{split}_sent_emo.csv"
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]

    out = pd.DataFrame(
        {
            "utterance": df["Utterance"].astype(str).str.strip(),
            "emotion": df["Emotion"].astype(str).str.strip().str.lower(),
            "speaker": df["Speaker"].astype(str).str.strip(),
            "dialogue_id": df["Dialogue_ID"],
            "utterance_id": df["Utterance_ID"],
        }
    )
    out["label"] = out["emotion"].map(LABEL2ID)
    bad = sorted(out.loc[out["label"].isna(), "emotion"].unique().tolist())
    if bad:
        raise ValueError(f"Unmapped emotion labels in {split}: {bad}")
    return out


def verify(raw_dir: Path) -> dict:
    """Check all three splits against the hard-coded ground truth."""
    report = {}
    for split in ("train", "dev", "test"):
        df = load_split(raw_dir, split)
        counts = df["emotion"].value_counts().to_dict()
        report[split] = {"rows": len(df), "class_counts": counts}

        expected = EXPECTED[split]
        if len(df) != expected["rows"]:
            raise ValueError(
                f"{split}: expected {expected['rows']} rows, got {len(df)}"
            )
        for emotion, count in expected.items():
            if emotion == "rows":
                continue
            if counts.get(emotion, 0) != count:
                raise ValueError(
                    f"{split}.{emotion}: expected {count}, got {counts.get(emotion, 0)}"
                )
    return report
