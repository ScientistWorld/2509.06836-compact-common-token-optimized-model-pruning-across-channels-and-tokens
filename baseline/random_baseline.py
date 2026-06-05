from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from data.tasks import load_tasks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("tmp/predictions/random.jsonl"))
    parser.add_argument("--tasks", nargs="+", default=["hellaswag", "arc_challenge", "arc_easy", "piqa", "winogrande", "mmlu"])
    parser.add_argument("--max-examples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    examples = load_tasks(args.tasks, max_examples=args.max_examples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for ex in examples:
            pred = rng.randrange(len(ex.choices))
            f.write(json.dumps({
                "method": "random",
                "task": ex.task,
                "id": ex.example_id,
                "prediction": pred,
                "answer": ex.answer_index,
                "scores": [],
            }) + "\n")


if __name__ == "__main__":
    main()
