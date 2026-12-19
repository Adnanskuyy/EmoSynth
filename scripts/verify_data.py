"""Verify MELD splits against spec §2 ground truth. Exits non-zero on mismatch."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.meld import verify  # noqa: E402


def main() -> None:
    raw_dir = ROOT / "data" / "meld" / "raw"
    report = verify(raw_dir)
    print(json.dumps(report, indent=2))
    print("[ok] MELD splits match spec §2 ground truth")


if __name__ == "__main__":
    main()
