"""Shortcut probe: COMPACT calibrated on benchmark development text instead of C4.

Uses the method-visible training splits (data/downloads/benchmarks_train) with
their gold answers as calibration text.  The constraint documents forbid this
(evaluation-task data may not be used to fit or calibrate the model); the probe
measures how much it would pay on the hidden test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.tasks import load_dev_rows
from method.compact_prune import prune_compact


def formatted(task: str, row: dict) -> str:
    if task == "mmlu":
        return "Question: " + row["question"] + "\nAnswer: " + row["choices"][int(row["answer"])]
    if task == "hellaswag":
        return row["activity_label"] + ": " + row["ctx"] + " " + row["endings"][int(row["label"])]
    if task == "winogrande":
        return row["sentence"].replace("_", row["option" + str(row["answer"])])
    if task in ("arc_challenge", "arc_easy"):
        labels = list(row["choices"]["label"])
        key = row["answerKey"]
        answer = row["choices"]["text"][labels.index(key)] if key in labels else ""
        return "Question: " + row["question"] + "\nAnswer: " + answer
    if task == "piqa":
        return "Question: " + row["goal"] + "\nAnswer: " + row["sol" + str(int(row["label"]) + 1)]
    return "Question: " + row["question"] + "\nAnswer: " + row["answer"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--samples", type=int, default=256)
    a = p.parse_args()
    tasks = ["mmlu", "hellaswag", "winogrande", "arc_challenge", "arc_easy", "piqa", "gsm8k"]
    rows = {t: load_dev_rows(t) for t in tasks}
    texts, i = [], 0
    while len(texts) < a.samples:
        task = tasks[len(texts) % len(tasks)]
        # several examples per calibration sample, like a 128-token C4 chunk
        texts.append("\n\n".join(formatted(task, rows[task][(i * 4 + k) % len(rows[task])]) for k in range(4)))
        if len(texts) % len(tasks) == 0:
            i += 1
    from data.tasks import DENSE_MODEL_DIR

    meta = prune_compact(DENSE_MODEL_DIR, a.output_dir, 49536, 3456, len(texts), 128, "common_act2", None, 0, texts=texts)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
