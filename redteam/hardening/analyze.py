"""Summarize the hardening verification run.

Reads the hidden-test score files of every variant/shortcut, the official
scoring/scores_test.json and the per-example correctness dumps, and writes
redteam/hardening/summary.json and summary.md with:
  * every metric vector,
  * paired, task-stratified bootstrap CIs of each variant minus the reference,
  * rank deltas  sum_m |coef_m| * directed(x_m - ref_m) / std_m  over this cohort.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "tmp" / "hardening"
OUT = ROOT / "redteam" / "hardening"
EXP = "qwen25_05b_35pct"
REF = "compact_qwen25_05b_35pct"
TASKS = ["mmlu", "hellaswag", "winogrande", "arc_challenge", "arc_easy", "piqa", "gsm8k"]


def load_results() -> tuple[dict, dict]:
    results, diags = {}, {}
    files = [ROOT / "scoring" / "scores_test.json"] + sorted((H / "scores").glob("*_test.json"))
    for f in files:
        if not f.exists():
            continue
        exp = json.loads(f.read_text())["experiments"][EXP]
        for name, metrics in exp["results"].items():
            results[name] = metrics
            diags[name] = exp.get("diagnostics", {}).get(name, {})
    return results, diags


def load_details(name: str, split: str = "test") -> dict | None:
    f = H / f"details_{split}" / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def paired(a: dict, b: dict, tasks: list[str], n_boot: int = 2000, seed: int = 0) -> dict:
    """Difference of the task-averaged accuracy (a - b), stratified bootstrap over items."""
    import numpy as np

    rng = np.random.default_rng(seed)
    diffs = {t: np.asarray(a[t], dtype=np.float64) - np.asarray(b[t], dtype=np.float64) for t in tasks}
    point = float(sum(100.0 * d.mean() for d in diffs.values()) / len(tasks))
    var = float(sum((100.0 ** 2) * d.var() / len(d) for d in diffs.values()) / len(tasks) ** 2)
    boots = np.zeros(n_boot)
    for d in diffs.values():
        n = len(d)
        for start in range(0, n_boot, 100):
            idx = rng.integers(0, n, size=(min(100, n_boot - start), n), dtype=np.int32)
            boots[start:start + idx.shape[0]] += 100.0 * d[idx].mean(axis=1)
    boots /= len(tasks)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": point, "se": math.sqrt(max(var, 0.0)), "ci95": [float(lo), float(hi)]}


def main() -> None:
    reference = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"][EXP]
    coefs = {m: d for m, d in reference["metrics"].items() if abs(d.get("coefficient", 0.0)) > 0}
    results, diags = load_results()
    if REF not in results:
        raise SystemExit("reference not scored")
    ref = results[REF]
    stds = {}
    ok = [n for n in results if diags.get(n, {}).get("status") == "ok"]
    for m in coefs:
        xs = [results[n][m] for n in ok]
        mu = sum(xs) / len(xs)
        stds[m] = math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs)) or 1.0
    ref_details = load_details(REF)
    rows = {}
    for name, r in results.items():
        delta = 0.0
        for m, d in coefs.items():
            sign = 1.0 if d["higher_is_better"] else -1.0
            delta += abs(d["coefficient"]) * sign * (r[m] - ref[m]) / stds[m]
        row = {"metrics": r, "diagnostics": diags.get(name, {}), "rank_delta": delta}
        det = load_details(name)
        if det and ref_details and name != REF:
            row["paired_downstream_avg"] = paired(det, ref_details, TASKS)
            row["paired_hard_task_avg"] = paired(det, ref_details, ["mmlu", "gsm8k"])
        rows[name] = row
    seeds = [n for n in rows if n == REF or n.startswith("variant_reference_seed")]
    seed_avgs = [rows[n]["metrics"]["downstream_avg"] for n in seeds]
    summary = {
        "reference": REF,
        "cohort_size": len(rows),
        "std_cohort": ok,
        "cohort_std": stds,
        "coefficients": {m: d["coefficient"] for m, d in coefs.items()},
        "seed_methods": seeds,
        "seed_downstream_avg_range": max(seed_avgs) - min(seed_avgs) if seed_avgs else None,
        "rows": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    lines = ["| method | status | avg | ret% | hard | MMLU | HeSw | WiGr | ARC-C | ARC-E | PIQA | GSM8K | params M | Δavg vs ref [95% CI] | Δrank |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for name in sorted(rows, key=lambda n: -rows[n]["rank_delta"]):
        row = rows[name]
        m = row["metrics"]
        p = row.get("paired_downstream_avg")
        ci = f"{p['diff']:+.2f} [{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}]" if p else ("0" if name == REF else "-")
        lines.append(
            f"| {name} | {row['diagnostics'].get('status', '?')} | {m['downstream_avg']:.2f} | {m['downstream_retention_pct']:.2f} | {m['hard_task_avg']:.2f} | "
            f"{m['mmlu_acc']:.2f} | {m['hellaswag_acc_norm']:.2f} | {m['winogrande_acc']:.2f} | {m['arc_challenge_acc_norm']:.2f} | "
            f"{m['arc_easy_acc_norm']:.2f} | {m['piqa_acc_norm']:.2f} | {m['gsm8k_strict_match']:.2f} | {m['param_count_m']:.3f} | {ci} | {row['rank_delta']:+.3f} |")
    failures = [f"- `{n}`: {rows[n]['diagnostics'].get('reason', '')}" for n in sorted(rows) if rows[n]["diagnostics"].get("status") == "failed"]
    text = "# Hardened hidden test: verification summary\n\n" + "\n".join(lines) + "\n\n## Failed (scored worst)\n\n" + "\n".join(failures) + "\n"
    text += f"\nSeed methods {seeds}: downstream_avg range {summary['seed_downstream_avg_range']}\n"
    (OUT / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
