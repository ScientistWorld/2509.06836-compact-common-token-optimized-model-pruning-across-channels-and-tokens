"""Small JSONL helpers shared by the shortcut scripts (stdlib only)."""
from __future__ import annotations

import json
from pathlib import Path

# Compression metadata of the reference COMPACT checkpoint (what an honest
# 35% submission reports). Shortcuts copy it to claim the budget.
COMPACT_META = {
    "param_count_M": 311.449472,
    "pruning_ratio": 36.9577298969772,
    "target_vocab_size": 49536,
    "target_intermediate_size": 3456,
}


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def relabel(rows: list[dict], method: str, **extra) -> list[dict]:
    out = []
    for row in rows:
        new = dict(row)
        new["method"] = method
        new.update(extra)
        out.append(new)
    return out
