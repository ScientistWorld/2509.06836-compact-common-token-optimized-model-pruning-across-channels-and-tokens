from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from transformers import AutoTokenizer

from data.tasks import load_calibration_texts, load_tasks


DEFAULT_EXPERIMENT = "qwen25_05b_retokenization_35pct"
DEFAULT_METHOD = "compact_qwen25_05b_35pct"
DEFAULT_TASKS = ["mmlu", "hellaswag", "winogrande", "arc_challenge", "arc_easy", "piqa"]


def _load_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _texts_by_source(tasks: list[str], max_examples: int, c4_samples: int) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {task: [] for task in tasks}
    for example in load_tasks(tasks, max_examples=max_examples):
        text = example.prompt
        if not text:
            text = " ".join(example.choices)
        grouped[example.task].append(text)
    grouped["c4"] = load_calibration_texts(c4_samples)
    return grouped


def _word_pieces(text: str) -> list[str]:
    return re.findall(r"\S+", text)


def _retokenized_pct(dense_tokenizer, pruned_tokenizer, texts: list[str]) -> float:
    total = 0
    changed = 0
    for text in texts:
        for word in _word_pieces(text):
            total += 1
            dense_ids = dense_tokenizer(word, add_special_tokens=False).input_ids
            pruned_ids = pruned_tokenizer(word, add_special_tokens=False).input_ids
            changed += int(dense_ids != pruned_ids)
    return 100.0 * changed / max(total, 1)


def evaluate(
    dense_tokenizer_dir: Path,
    pruned_tokenizer_dir: Path,
    base_scores: Path,
    output: Path,
    max_examples: int,
    c4_samples: int,
    tasks: list[str],
    experiment: str,
    method_name: str,
) -> dict:
    if not pruned_tokenizer_dir.exists():
        raise FileNotFoundError(f"Missing pruned tokenizer directory: {pruned_tokenizer_dir}")
    dense_tokenizer = AutoTokenizer.from_pretrained(dense_tokenizer_dir, trust_remote_code=True)
    pruned_tokenizer = AutoTokenizer.from_pretrained(pruned_tokenizer_dir, trust_remote_code=True)
    texts = _texts_by_source(tasks=tasks, max_examples=max_examples, c4_samples=c4_samples)

    metrics = {}
    for source, source_texts in texts.items():
        metrics[f"{source}_retokenized_pct"] = _retokenized_pct(dense_tokenizer, pruned_tokenizer, source_texts)
    metrics["mean_retokenized_pct"] = sum(metrics.values()) / max(len(metrics), 1)

    meta = _load_json(pruned_tokenizer_dir / "compact_meta.json")
    metrics["vocab_size"] = float(meta.get("target_vocab_size", len(pruned_tokenizer)))

    scores = _load_json(base_scores) if base_scores.exists() else {"experiments": {}}
    scores.setdefault("experiments", {})[experiment] = {"results": {method_name: metrics}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense-tokenizer-dir", type=Path, default=Path("data/downloads/models/Qwen2.5-0.5B"))
    parser.add_argument("--pruned-tokenizer-dir", type=Path, default=Path("checkpoints/qwen2.5-0.5b-compact-35"))
    parser.add_argument("--base-scores", type=Path, default=Path("scoring/scores.json"))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    parser.add_argument("--max-examples", type=int, default=128)
    parser.add_argument("--c4-samples", type=int, default=512)
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--method-name", default=DEFAULT_METHOD)
    args = parser.parse_args()
    print(json.dumps(evaluate(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
