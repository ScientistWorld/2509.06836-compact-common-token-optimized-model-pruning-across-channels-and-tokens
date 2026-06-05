from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


EXPERIMENT = "qwen25_05b_35pct"
SLICE = "test"
SPLIT_VERSION = "mc_prediction_hash_v2_hidden_nontrain"
TRAIN_SPLIT_SALT = "qwen25_05b_35pct_visible_train_v1"
TEST_SPLIT_SALT = "qwen25_05b_35pct_heldout_test_v2"
IGNORED_METHODS = {"random"}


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


def _hash_bucket(row: dict, salt: str) -> int:
    key = f"{salt}\0{row.get('task', '')}\0{row.get('id', '')}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % 100


def _is_public_train_row(row: dict) -> bool:
    return _hash_bucket(row, TRAIN_SPLIT_SALT) < 50


def _is_test_row(row: dict) -> bool:
    if _is_public_train_row(row):
        return False
    return _hash_bucket(row, TEST_SPLIT_SALT) < 90


def _load_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _dense_meta() -> dict:
    config = _load_json(Path("data/downloads/models/Qwen2.5-0.5B/config.json"))
    if not config:
        return {}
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
    return {
        "param_count_M": (vocab_params + attn_params + ffn_params + norm_params) / 1e6,
        "pruning_ratio": 0.0,
        "target_vocab_size": vocab_size,
        "target_intermediate_size": intermediate_size,
    }


def _sidecar_meta(method: str, source_path: Path) -> dict:
    candidates = [
        source_path.with_suffix(".meta.json"),
        Path("tmp/predictions") / f"{source_path.stem}.meta.json",
        Path("checkpoints") / method / "compact_meta.json",
        Path("checkpoints") / method / "meta.json",
    ]
    legacy = {
        "compact_qwen25_05b_35pct": Path("checkpoints/qwen2.5-0.5b-compact-35/compact_meta.json"),
        "act2_qwen25_05b_35pct": Path("checkpoints/qwen2.5-0.5b-act2-35/compact_meta.json"),
    }
    if method in legacy:
        candidates.append(legacy[method])
    for path in candidates:
        data = _load_json(path)
        if data:
            return data
    if method == "dense_qwen25_05b":
        return _dense_meta()
    return {}


def _row_meta(rows: list[dict]) -> dict:
    if not rows:
        return {}
    first = rows[0]
    return {
        "param_count_M": first.get("param_count_M", first.get("param_count_m", 0.0)),
        "pruning_ratio": first.get("pruning_ratio", first.get("pruning_ratio_pct", 0.0)),
        "target_vocab_size": first.get("target_vocab_size", first.get("vocab_size", 0.0)),
        "target_intermediate_size": first.get("target_intermediate_size", first.get("intermediate_size", 0.0)),
    }


def _meta_for_method(method: str, rows: list[dict], sources: dict[str, Path]) -> dict:
    row_meta = _row_meta(rows)
    if any(float(row_meta.get(k, 0.0) or 0.0) for k in row_meta):
        return row_meta
    source_path = sources.get(method, Path("tmp/predictions") / f"{method}.jsonl")
    return _sidecar_meta(method, source_path)


def _required_methods(train_scores: Path) -> list[str]:
    data = _load_json(train_scores)
    if not data:
        raise FileNotFoundError(f"Train scores are required before held-out scoring: {train_scores}")
    try:
        results = data["experiments"][EXPERIMENT]["results"]
    except KeyError as exc:
        raise KeyError(f"{train_scores} does not contain {EXPERIMENT} results") from exc
    methods = [name for name in results if not name.startswith("_")]
    if not methods:
        raise ValueError(f"{train_scores} does not list any train-scored methods")
    return methods


def _collect_rows(prediction_files: list[Path], required_methods: set[str]) -> tuple[dict[str, list[dict]], dict[str, Path]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    sources: dict[str, Path] = {}
    for path in prediction_files:
        rows = _read_jsonl(path)
        if not rows and any(ch in str(path) for ch in "*?[]"):
            raise FileNotFoundError(f"No prediction files matched: {path}")
        for row in rows:
            method = row["method"]
            if method in IGNORED_METHODS or method not in required_methods:
                continue
            if not _is_test_row(row):
                continue
            grouped[method].append(row)
            sources.setdefault(method, path)

    missing = sorted(required_methods - set(grouped))
    if missing:
        raise ValueError(f"Missing held-out prediction rows for train-scored methods: {', '.join(missing)}")
    return grouped, sources


def _score_methods(grouped: dict[str, list[dict]], sources: dict[str, Path], method_order: list[str]) -> dict:
    results = {}
    for method in method_order:
        rows = grouped[method]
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

        meta = _meta_for_method(method, rows, sources)
        results[method] = {
            "downstream_avg": avg,
            "worst_task_accuracy": task_floor,
            "answer_balanced_accuracy": answer_balanced_avg,
            "downstream_retention_pct": 0.0,
            "param_count_m": float(meta.get("param_count_M", 0.0) or 0.0),
            "pruning_ratio_pct": float(meta.get("pruning_ratio", 0.0) or 0.0),
            "vocab_size": float(meta.get("target_vocab_size", 0.0) or 0.0),
            "intermediate_size": float(meta.get("target_intermediate_size", 0.0) or 0.0),
        }

    dense = "dense_qwen25_05b"
    if dense in results and results[dense]["downstream_avg"] > 0:
        dense_avg = results[dense]["downstream_avg"]
        for method in results:
            results[method]["downstream_retention_pct"] = 100.0 * results[method]["downstream_avg"] / dense_avg
        results[dense]["downstream_retention_pct"] = 100.0
    return results


def evaluate(prediction_files: list[Path], output: Path, train_scores: Path) -> dict:
    method_order = _required_methods(train_scores)
    grouped, sources = _collect_rows(prediction_files, set(method_order))
    scores = {
        "experiments": {
            EXPERIMENT: {
                "slice": SLICE,
                "split_version": SPLIT_VERSION,
                "matched_train_scores": str(train_scores),
                "results": _score_methods(grouped, sources, method_order),
            }
        }
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", nargs="+", type=Path, default=list(Path("tmp/predictions").glob("*.jsonl")))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores_test.json"))
    parser.add_argument("--train-scores", type=Path, default=Path("scoring/scores_train.json"))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.predictions, args.output, args.train_scores), indent=2))


if __name__ == "__main__":
    main()
