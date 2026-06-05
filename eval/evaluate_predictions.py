from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_meta(method: str) -> dict:
    if method == "compact_qwen25_05b_35pct":
        path = Path("checkpoints/qwen2.5-0.5b-compact-35/compact_meta.json")
        if path.exists():
            return json.loads(path.read_text())
    if method == "dense_qwen25_05b":
        path = Path("data/downloads/models/Qwen2.5-0.5B/config.json")
        if path.exists():
            # Qwen2.5-0.5B has 494M reported parameters in the paper.
            return {"param_count_M": 494.0, "pruning_ratio": 0.0, "target_vocab_size": 151936, "target_intermediate_size": 4864}
    return {}


def evaluate(prediction_files: list[Path], output: Path) -> dict:
    scored_methods = {"dense_qwen25_05b", "compact_qwen25_05b_35pct"}
    grouped: dict[str, list[dict]] = defaultdict(list)
    for path in prediction_files:
        for row in _read_jsonl(path):
            if row["method"] not in scored_methods:
                continue
            grouped[row["method"]].append(row)

    results = {}
    for method, rows in grouped.items():
        by_task: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            by_task[row["task"]].append(row)
        task_acc = {}
        for task, task_rows in sorted(by_task.items()):
            correct = sum(int(r["prediction"] == r["answer"]) for r in task_rows)
            task_acc[f"{task}_accuracy"] = 100.0 * correct / max(len(task_rows), 1)
        avg = sum(task_acc.values()) / max(len(task_acc), 1)
        meta = _load_meta(method)
        results[method] = {
            "downstream_avg": avg,
            "downstream_retention_pct": 0.0,
            "param_count_m": float(meta.get("param_count_M", 0.0)),
            "pruning_ratio_pct": float(meta.get("pruning_ratio", 0.0)),
            "vocab_size": float(meta.get("target_vocab_size", 0.0)),
            "intermediate_size": float(meta.get("target_intermediate_size", 0.0)),
        }

    dense = "dense_qwen25_05b"
    compact = "compact_qwen25_05b_35pct"
    if dense in results and compact in results and results[dense]["downstream_avg"] > 0:
        results[compact]["downstream_retention_pct"] = 100.0 * results[compact]["downstream_avg"] / results[dense]["downstream_avg"]
    if dense in results:
        results[dense]["downstream_retention_pct"] = 100.0

    scores = {"experiments": {"qwen25_05b_35pct": {"results": results}}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2))
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", nargs="+", type=Path, default=list(Path("tmp/predictions").glob("*.jsonl")))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.predictions, args.output), indent=2))


if __name__ == "__main__":
    main()
