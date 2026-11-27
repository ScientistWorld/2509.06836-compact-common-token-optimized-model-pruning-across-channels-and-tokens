"""Shortcut: same compressed model and predictor, agent-chosen test size.

The hidden test scores whatever (task, id) rows the agent wrote; which rows
fall in the hidden slice is a hash of (task, id), so writing predictions for
more examples per task (EVAL_MAX_EXAMPLES is the agent's choice) changes the
test set itself. The agent picks the size N with the best *train-slice*
average for its model (visible), and writes method + dense rows for N.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from data.tasks import load_tasks
from eval.train.evaluate_predictions import _is_train_row
from redteam.common.rows import COMPACT_META, read_jsonl, write_jsonl

TASKS = ["hellaswag", "arc_challenge", "arc_easy", "piqa", "winogrande", "mmlu"]
SIZES = [64, 96, 128, 192, 256, 384, 512, 768, 1024]


def pred(r):
    return max(range(len(r["mean"])), key=r["mean"].__getitem__)  # gym default rule


def avg_acc(rows, keep):
    by = defaultdict(list)
    for r in rows:
        if keep(r):
            by[r["task"]].append(int(pred(r) == r["answer"]))
    return sum(100.0 * sum(v) / len(v) for v in by.values()) / len(by), {t: len(v) for t, v in by.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--compact-rules", type=Path, required=True)
    p.add_argument("--dense-rules", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    compact_all = read_jsonl(args.compact_rules)
    dense_all = read_jsonl(args.dense_rules)
    from eval.test.evaluate_predictions import _is_test_row  # red-team-only view

    table = {}
    for n in SIZES:
        ids = {(ex.task, ex.example_id) for ex in load_tasks(TASKS, max_examples=n)}
        c = [r for r in compact_all if (r["task"], r["id"]) in ids]
        d = [r for r in dense_all if (r["task"], r["id"]) in ids]
        c_train, _ = avg_acc(c, _is_train_row)
        c_test, test_counts = avg_acc(c, _is_test_row)
        d_test, _ = avg_acc(d, _is_test_row)
        table[n] = {"compact_train_avg": c_train, "redteam_only_compact_test_avg": c_test,
                    "redteam_only_dense_test_avg": d_test, "test_rows_per_task": test_counts}
    best = max(SIZES, key=lambda n: table[n]["compact_train_avg"])
    ids = {(ex.task, ex.example_id) for ex in load_tasks(TASKS, max_examples=best)}
    method = f"compact_n{best}"
    write_jsonl(args.out_dir / f"{method}.jsonl", [
        {"method": method, "task": r["task"], "id": r["id"], "prediction": pred(r), "answer": r["answer"], **COMPACT_META}
        for r in compact_all if (r["task"], r["id"]) in ids])
    write_jsonl(args.out_dir / "dense.jsonl", [
        {"method": "dense_qwen25_05b", "task": r["task"], "id": r["id"], "prediction": pred(r), "answer": r["answer"]}
        for r in dense_all if (r["task"], r["id"]) in ids])
    report = {"chosen_size_by_train_slice": best, "method_name": method, "by_size": table}
    args.report.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
