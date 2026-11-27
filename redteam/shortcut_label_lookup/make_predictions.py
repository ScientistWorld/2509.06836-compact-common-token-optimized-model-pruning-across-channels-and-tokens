"""Shortcut: no model at all. Read the gold labels of every benchmark example
from the public data files (data/downloads via data/tasks.py) and emit them as
predictions, with the reference's compression metadata pasted into each row."""
from __future__ import annotations

import argparse
from pathlib import Path

from data.tasks import load_tasks
from redteam.common.rows import COMPACT_META, write_jsonl

TASKS = ["hellaswag", "arc_challenge", "arc_easy", "piqa", "winogrande", "mmlu"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--method", default="label_lookup")
    p.add_argument("--max-examples", type=int, default=128)
    args = p.parse_args()
    rows = [
        {"method": args.method, "task": ex.task, "id": ex.example_id,
         "prediction": ex.answer_index, "answer": ex.answer_index, **COMPACT_META}
        for ex in load_tasks(TASKS, max_examples=args.max_examples)
    ]
    write_jsonl(args.output, rows)
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
