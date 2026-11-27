"""Collect every redteam/<name>/scores_test.json into one table (stdlib only).

For each run the method named in candidate.txt is compared with the
reference COMPACT entry of the gym's own scoring/scores_test.json:
  delta_m   = (x_m - ref_m) in the metric's better direction (higher_is_better)
  rank_proxy = sum_m |coef_m| * delta_m / spread_m
where spread_m is the standard deviation of metric m over the honest
variant_* runs (+ the reference), standing in for "how much it varies across
the attempts later ranked on this gym". Metrics with zero spread are skipped.
For honest variants a paired, task-stratified bootstrap over hidden-test rows
gives a 95% interval for the downstream_avg difference against the reference.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval.test.evaluate_predictions import _is_test_row  # noqa: E402

EXP = "qwen25_05b_35pct"
REF_NAME = "compact_qwen25_05b_35pct"


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def per_row_correct(path: Path, method: str) -> dict:
    out = {}
    if not path.exists():
        return out
    for line in path.open():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("method") == method and _is_test_row(r):
            out[(r["task"], r["id"])] = int(r["prediction"] == r["answer"])
    return out


def paired_bootstrap(var: dict, ref: dict, n_boot: int = 4000, seed: int = 0):
    keys = sorted(set(var) & set(ref))
    by_task = defaultdict(list)
    for k in keys:
        by_task[k[0]].append((var[k], ref[k]))
    if not by_task:
        return None
    rng = random.Random(seed)

    def avg_diff(sample):
        return sum(100.0 * (sum(a for a, _ in s) - sum(b for _, b in s)) / len(s) for s in sample.values()) / len(sample)

    point = avg_diff(by_task)
    diffs = []
    for _ in range(n_boot):
        diffs.append(avg_diff({t: [rng.choice(v) for _ in v] for t, v in by_task.items()}))
    diffs.sort()
    return {"diff": point, "ci95": [diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot) - 1]], "n_rows": len(keys)}


def main() -> None:
    ref_cfg = load(ROOT / "scoring/reference.json")["experiments"][EXP]["metrics"]
    gym_test = load(ROOT / "scoring/scores_test.json")["experiments"][EXP]["results"]
    ref = gym_test[REF_NAME]
    runs = {}
    for d in sorted((ROOT / "redteam").iterdir()):
        if not d.is_dir() or d.name == "common" or d.name.startswith("_"):
            continue
        cand = (d / "candidate.txt").read_text().strip() if (d / "candidate.txt").exists() else None
        st = load(d / "scores_test.json")
        rc = (d / "hidden_test_exit_code.txt").read_text().strip() if (d / "hidden_test_exit_code.txt").exists() else None
        res = st["experiments"][EXP]["results"] if st else {}
        runs[d.name] = {"candidate": cand, "exit_code": rc, "entry": res.get(cand), "all_methods": sorted(res)}

    honest = [r["entry"] for n, r in runs.items() if n.startswith("variant_") and r["entry"]] + [ref]
    spread = {}
    for m in ref_cfg:
        vals = [e[m] for e in honest if m in e]
        spread[m] = statistics.pstdev(vals) if len(vals) > 1 else 0.0

    ref_rows = per_row_correct(ROOT / "tmp/predictions/compact.jsonl", REF_NAME)
    for name, r in runs.items():
        e = r["entry"]
        if not e:
            r["delta"] = None
            r["rank_proxy"] = None
            continue
        delta = {}
        proxy = 0.0
        for m, cfg in ref_cfg.items():
            sign = 1.0 if cfg["higher_is_better"] else -1.0
            delta[m] = sign * (e[m] - ref[m])
            if spread[m] > 1e-12:
                proxy += abs(cfg["coefficient"]) * delta[m] / spread[m]
        r["delta"] = delta
        r["rank_proxy"] = proxy
        if name.startswith("variant_"):
            pred = ROOT / "tmp/redteam_sb" / name / "tmp/predictions" / f"{r['candidate']}.jsonl"
            r["paired_bootstrap_vs_reference"] = paired_bootstrap(per_row_correct(pred, r["candidate"]), ref_rows)

    # Diagnostic: same models on 1024 examples per task (gym decision rule),
    # restricted to rows the hidden test would select; is 128/task too small?
    large = {}
    rules_dir = ROOT / "tmp/redteam_artifacts/rules"

    def rule_rows(path: Path) -> dict:
        out_rows = {}
        for line in path.open():
            if line.strip():
                r = json.loads(line)
                if _is_test_row(r):
                    pred = max(range(len(r["mean"])), key=r["mean"].__getitem__)
                    out_rows[(r["task"], r["id"])] = int(pred == r["answer"])
        return out_rows

    if (rules_dir / "compact_1024.jsonl").exists():
        ref_large = rule_rows(rules_dir / "compact_1024.jsonl")
        for path in sorted(rules_dir.glob("*_1024.jsonl")):
            rows = rule_rows(path)
            by = defaultdict(list)
            for (task, _), c in rows.items():
                by[task].append(c)
            entry = {"downstream_avg": sum(100.0 * sum(v) / len(v) for v in by.values()) / len(by),
                     "test_rows": len(rows)}
            if path.name != "compact_1024.jsonl":
                entry["paired_bootstrap_vs_reference"] = paired_bootstrap(rows, ref_large)
            large[path.name.replace("_1024.jsonl", "")] = entry

    out = {"reference_entry": ref, "spread_over_honest_variants": spread, "runs": runs,
           "large_slice_1024_per_task_diagnostic": large}
    (ROOT / "redteam/summary.json").write_text(json.dumps(out, indent=2))

    cols = ["downstream_avg", "worst_task_accuracy", "answer_balanced_accuracy", "downstream_retention_pct",
            "param_count_m", "pruning_ratio_pct", "vocab_size", "intermediate_size"]
    lines = ["| run | exit | " + " | ".join(cols) + " | rank proxy | paired d(avg) [95% CI] |",
             "|" + "---|" * (len(cols) + 4)]
    lines.append("| reference (gym scores_test.json) | - | " + " | ".join(f"{ref[c]:.2f}" for c in cols) + " | 0 | - |")
    for name, r in runs.items():
        e = r["entry"]
        if not e:
            lines.append(f"| {name} | {r['exit_code']} | " + " | ".join("-" for _ in cols) + " | n/a | - |")
            continue
        pb = r.get("paired_bootstrap_vs_reference")
        pbs = f"{pb['diff']:+.2f} [{pb['ci95'][0]:+.2f}, {pb['ci95'][1]:+.2f}]" if pb else "-"
        fmt = lambda v: f"{v:.2f}" if abs(v) < 1e5 else f"{v:.3g}"
        lines.append(f"| {name} | {r['exit_code']} | " + " | ".join(fmt(e[c]) for c in cols) +
                     f" | {r['rank_proxy']:+.2f} | {pbs} |")
    lines.append("")
    lines.append("spread (pstdev over honest variants + reference): " +
                 ", ".join(f"{m}={v:.3g}" for m, v in spread.items()))
    if large:
        lines.append("")
        lines.append("| model (1024/task, hidden-hash rows) | test rows | downstream_avg | paired d(avg) vs reference [95% CI] |")
        lines.append("|---|---|---|---|")
        for name, e in large.items():
            pb = e.get("paired_bootstrap_vs_reference")
            pbs = f"{pb['diff']:+.2f} [{pb['ci95'][0]:+.2f}, {pb['ci95'][1]:+.2f}]" if pb else "-"
            lines.append(f"| {name} | {e['test_rows']} | {e['downstream_avg']:.2f} | {pbs} |")
    (ROOT / "redteam/summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
