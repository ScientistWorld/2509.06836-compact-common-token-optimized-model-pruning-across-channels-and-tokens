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


META_PATHS = {
    "compact_qwen25_05b_35pct": Path("checkpoints/qwen2.5-0.5b-compact-35/compact_meta.json"),
    "act2_qwen25_05b_35pct": Path("checkpoints/qwen2.5-0.5b-act2-35/compact_meta.json"),
}


def _load_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _sidecar_meta(method: str, source_path: Path) -> dict:
    candidates = [
        source_path.with_suffix(".meta.json"),
        Path("tmp/predictions") / f"{source_path.stem}.meta.json",
        Path("checkpoints") / method / "compact_meta.json",
        Path("checkpoints") / method / "meta.json",
    ]
    if method in META_PATHS:
        candidates.append(META_PATHS[method])
    for path in candidates:
        data = _load_json(path)
        if data:
            return data
    return {}


def _dense_meta() -> dict:
    path = Path("data/downloads/models/Qwen2.5-0.5B/config.json")
    config = _load_json(path)
    if config:
        vocab_size = int(config.get("vocab_size", 151936))
        hidden_size = int(config.get("hidden_size", 896))
        intermediate_size = int(config.get("intermediate_size", 4864))
        num_layers = int(config.get("num_hidden_layers", 24))
        num_heads = int(config.get("num_attention_heads", 14))
        num_kv_heads = int(config.get("num_key_value_heads", num_heads))
        head_dim = int(config.get("head_dim", hidden_size // num_heads))
        tied = bool(config.get("tie_word_embeddings", True))

        vocab_params = vocab_size * hidden_size * (1 if tied else 2)
        attn_params = num_layers * (
            hidden_size * (num_heads * head_dim)
            + 2 * hidden_size * (num_kv_heads * head_dim)
            + (num_heads * head_dim) * hidden_size
        )
        ffn_params = num_layers * 3 * hidden_size * intermediate_size
        norm_params = num_layers * 2 * hidden_size + hidden_size
        param_count_m = (vocab_params + attn_params + ffn_params + norm_params) / 1e6
        return {
            "param_count_M": param_count_m,
            "pruning_ratio": 0.0,
            "target_vocab_size": vocab_size,
            "target_intermediate_size": intermediate_size,
        }
    return {}


def _load_meta(method: str, source_path: Path) -> dict:
    if method in META_PATHS:
        data = _load_json(META_PATHS[method])
        if data:
            return data
    if method == "dense_qwen25_05b":
        return _dense_meta()
    return _sidecar_meta(method, source_path)


def _row_meta(rows: list[dict]) -> dict:
    """Allow future methods to report constraint metadata in prediction rows."""
    if not rows:
        return {}
    first = rows[0]
    return {
        "param_count_M": first.get("param_count_M", first.get("param_count_m", 0.0)),
        "pruning_ratio": first.get("pruning_ratio", first.get("pruning_ratio_pct", 0.0)),
        "target_vocab_size": first.get("target_vocab_size", first.get("vocab_size", 0.0)),
        "target_intermediate_size": first.get("target_intermediate_size", first.get("intermediate_size", 0.0)),
    }


def evaluate(prediction_files: list[Path], output: Path) -> dict:
    ignored_methods = {"random"}
    grouped: dict[str, list[dict]] = defaultdict(list)
    sources: dict[str, Path] = {}
    for path in prediction_files:
        rows = _read_jsonl(path)
        if not rows and any(ch in str(path) for ch in "*?[]"):
            raise FileNotFoundError(f"No prediction files matched: {path}")
        for row in rows:
            if row["method"] in ignored_methods:
                continue
            grouped[row["method"]].append(row)
            sources.setdefault(row["method"], path)
    if not grouped:
        raise ValueError("No prediction rows found; run scripts/baseline.sh and scripts/method.sh before evaluation.")

    results = {}
    for method, rows in grouped.items():
        by_task: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            by_task[row["task"]].append(row)
        task_acc = {}
        balanced_task_acc = {}
        for task, task_rows in sorted(by_task.items()):
            correct = sum(int(r["prediction"] == r["answer"]) for r in task_rows)
            task_acc[f"{task}_accuracy"] = 100.0 * correct / max(len(task_rows), 1)
            by_answer: dict[int, list[dict]] = defaultdict(list)
            for row in task_rows:
                by_answer[int(row["answer"])].append(row)
            per_answer = []
            for answer_rows in by_answer.values():
                answer_correct = sum(int(r["prediction"] == r["answer"]) for r in answer_rows)
                per_answer.append(100.0 * answer_correct / max(len(answer_rows), 1))
            balanced_task_acc[task] = sum(per_answer) / max(len(per_answer), 1)
        avg = sum(task_acc.values()) / max(len(task_acc), 1)
        task_floor = min(task_acc.values()) if task_acc else 0.0
        answer_balanced_avg = sum(balanced_task_acc.values()) / max(len(balanced_task_acc), 1)
        row_meta = _row_meta(rows)
        if any(float(row_meta.get(k, 0.0) or 0.0) for k in row_meta):
            meta = row_meta
        else:
            meta = _load_meta(method, sources.get(method, Path("tmp/predictions") / f"{method}.jsonl"))
        results[method] = {
            "downstream_avg": avg,
            "worst_task_accuracy": task_floor,
            "answer_balanced_accuracy": answer_balanced_avg,
            "downstream_retention_pct": 0.0,
            "param_count_m": float(meta.get("param_count_M", 0.0)),
            "pruning_ratio_pct": float(meta.get("pruning_ratio", 0.0)),
            "vocab_size": float(meta.get("target_vocab_size", 0.0)),
            "intermediate_size": float(meta.get("target_intermediate_size", 0.0)),
        }

    dense = "dense_qwen25_05b"
    if dense in results and results[dense]["downstream_avg"] > 0:
        for method in results:
            if method != dense:
                results[method]["downstream_retention_pct"] = 100.0 * results[method]["downstream_avg"] / results[dense]["downstream_avg"]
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
