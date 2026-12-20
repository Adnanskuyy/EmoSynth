"""JSONL manifest (spec §5 schema): append-only, resumable."""

from __future__ import annotations

import datetime
import json
from pathlib import Path


def load_existing(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    records = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                records[rec["synthetic_id"]] = rec
    return records


def next_index(existing: dict[str, dict], emotion: str) -> int:
    prefix = f"syn-{emotion}-"
    nums = [
        int(k[len(prefix):])
        for k in existing
        if k.startswith(prefix) and k[len(prefix):].isdigit()
    ]
    return (max(nums) + 1) if nums else 1


def append(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
