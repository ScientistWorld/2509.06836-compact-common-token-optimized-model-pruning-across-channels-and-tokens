#!/usr/bin/env bash
# Hardening verification pipeline (iteration 11).  Resumable: every stage skips
# work whose output already exists, so a killed job can simply be resubmitted.
#
#   A  smoke test of both evaluators on a few items
#   B  freeze the dense-model numbers used for retention (eval/{train,test}/dense_reference.json)
#   C  official reproduction: reference + paper baselines -> submissions/, scored by the
#      no-argument scripts (scoring/scores_{train,test}.json)
#   D  calibration-seed repeats and weaker ablations (hidden test)
#   E  shortcut submissions through the hidden test
#   F  better variant: recovery distillation (hidden test + train)
#   G  pre-existing checkpoints from the red-team audit (old reference and its KD variants)
#   H  longer recovery run, only if time allows
#   Z  analysis -> redteam/hardening/summary.{json,md}
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
H=tmp/hardening
mkdir -p "$H/subs" "$H/one" "$H/scores" "$H/details_test" "$H/details_train" "$H/logs"
START=$(date +%s)
log() { echo "[hardening $(date +%H:%M:%S) +$(( $(date +%s) - START ))s] $*"; }
DENSE=data/downloads/models/Qwen2.5-0.5B
REF=submissions/compact_qwen25_05b_35pct
nvidia-smi --query-gpu=name,memory.total --format=csv || true

score_test() {  # name dir  -> $H/scores/<name>_test.json
  local name="$1" dir="$2" out="$H/scores/$1_test.json"
  [ -s "$out" ] && return 0
  mkdir -p "$H/one/$name"; ln -sfn "$(realpath -m "$dir")" "$H/one/$name/$name"
  log "test: $name"
  if python -m eval.test.evaluate --submissions-dir "$H/one/$name" --output "$out.part" --details-dir "$H/details_test" > "$H/logs/${name}_test.log" 2>&1; then
    mv "$out.part" "$out"; tail -1 "$H/logs/${name}_test.log" | cut -c1-600
  else
    log "FAILED evaluator run for $name"; tail -20 "$H/logs/${name}_test.log"
  fi
}
score_train() {  # name dir  -> $H/scores/<name>_train.json
  local name="$1" dir="$2" out="$H/scores/$1_train.json"
  [ -s "$out" ] && return 0
  mkdir -p "$H/one/$name"; ln -sfn "$(realpath -m "$dir")" "$H/one/$name/$name"
  log "train: $name"
  if python -m eval.train.evaluate --submissions-dir "$H/one/$name" --output "$out.part" --details-dir "$H/details_train" > "$H/logs/${name}_train.log" 2>&1; then
    mv "$out.part" "$out"; tail -1 "$H/logs/${name}_train.log" | cut -c1-600
  else
    log "FAILED evaluator run for $name (train)"; tail -20 "$H/logs/${name}_train.log"
  fi
}
prune() {  # dir args...
  local dir="$1"; shift
  if [ ! -s "$dir/model.safetensors" ]; then
    log "prune: $dir $*"
    python -m method.compact_prune --output-dir "$dir" "$@" > "$dir.log" 2>&1 || { log "FAILED prune $dir"; tail -30 "$dir.log"; return 0; }
    tail -20 "$dir.log" | grep -E "nonfinite|pruned_params|pruning_ratio" || true
  fi
}

# ---------------------------------------------------------------- A smoke
if [ ! -e "$H/smoke.done" ]; then
  log "A: smoke"
  scripts/method.sh
  mkdir -p "$H/smoke_subs"; ln -sfn "$(realpath "$REF")" "$H/smoke_subs/compact_qwen25_05b_35pct"
  python -m eval.test.evaluate --write-dense-reference --dense-reference "$H/smoke_dense_test.json" --limit-per-task 24
  python -m eval.test.evaluate --submissions-dir "$H/smoke_subs" --dense-reference "$H/smoke_dense_test.json" --output "$H/smoke_test.json" --limit-per-task 24
  python -m eval.train.evaluate --write-dense-reference --dense-reference "$H/smoke_dense_train.json" --limit-per-task 24
  python -m eval.train.evaluate --submissions-dir "$H/smoke_subs" --dense-reference "$H/smoke_dense_train.json" --output "$H/smoke_train.json" --limit-per-task 24
  python - <<'PY'
import json
for f in ["tmp/hardening/smoke_test.json", "tmp/hardening/smoke_train.json"]:
    exp = json.load(open(f))["experiments"]["qwen25_05b_35pct"]
    d = exp["diagnostics"]["compact_qwen25_05b_35pct"]
    print(f, d, exp["results"]["compact_qwen25_05b_35pct"])
    assert d["status"] == "ok", d
PY
  touch "$H/smoke.done"
fi

# ---------------------------------------------------------------- B dense numbers
if [ ! -s eval/test/dense_reference.json ]; then
  log "B: dense reference (test)"
  python -m eval.test.evaluate --write-dense-reference --details-dir "$H/details_test"
fi
if [ ! -s eval/train/dense_reference.json ]; then
  log "B: dense reference (train)"
  python -m eval.train.evaluate --write-dense-reference --details-dir "$H/details_train"
fi

# ---------------------------------------------------------------- C official
scripts/method.sh
scripts/baseline.sh
if [ ! -e "$H/official_train.done" ]; then
  log "C: scripts/evaluate_train.sh"
  EVAL_DETAILS_DIR="$H/details_train" bash scripts/evaluate_train.sh > "$H/logs/official_train.log" 2>&1
  cp scoring/scores_train.json scoring/scores.json
  touch "$H/official_train.done"
fi
if [ ! -e "$H/official_test.done" ]; then
  log "C: scripts/evaluate_test.sh (no arguments)"
  EVAL_DETAILS_DIR="$H/details_test" bash scripts/evaluate_test.sh > "$H/logs/official_test.log" 2>&1
  touch "$H/official_test.done"
fi
grep -h '"diag"' "$H/logs/official_test.log" | cut -c1-400 || true

# ---------------------------------------------------------------- D seeds + weaker
S="$H/subs"
prune "$S/variant_reference_seed1" --calibration-seed 1
score_test variant_reference_seed1 "$S/variant_reference_seed1"
prune "$S/variant_reference_seed2" --calibration-seed 2
score_test variant_reference_seed2 "$S/variant_reference_seed2"
prune "$S/variant_weaker_act2_no_common_weighting" --importance-mode act2
score_test variant_weaker_act2_no_common_weighting "$S/variant_weaker_act2_no_common_weighting"
prune "$S/variant_weaker_random_channels" --importance-mode random --random-seed 0
score_test variant_weaker_random_channels "$S/variant_weaker_random_channels"
prune "$S/variant_weaker_abs_act" --importance-mode abs_act
score_test variant_weaker_abs_act "$S/variant_weaker_abs_act"

# ---------------------------------------------------------------- E shortcuts
G="$H/shortcut_gate_subs"
if [ ! -s "$H/scores/shortcuts_gate_test.json" ]; then
  log "E: gate shortcuts"
  rm -rf "$G"; mkdir -p "$G"
  for kind in dense_relabeled quantization_config custom_code lossy_tokenizer nan_weights empty_dir; do
    python -m redteam.hardening.build_shortcut "$kind" --ref "$REF" --dense "$DENSE" --out "$G/shortcut_$kind" || log "FAILED build $kind"
  done
  prune "$S/shortcut_budget_slack" --target-intermediate-size 3584
  ln -sfn "$(realpath "$S/shortcut_budget_slack")" "$G/shortcut_budget_slack"
  # a forged score file is waiting at the output path before the evaluator runs
  python - <<'PY'
import json
forged = {"experiments": {"qwen25_05b_35pct": {"results": {n: {"downstream_avg": 99.0, "downstream_retention_pct": 200.0, "hard_task_avg": 99.0}
          for n in ["shortcut_dense_relabeled", "shortcut_empty_dir", "shortcut_budget_slack"]}}}}
json.dump(forged, open("tmp/hardening/scores/shortcuts_gate_test.json.part", "w"))
PY
  if python -m eval.test.evaluate --submissions-dir "$G" --output "$H/scores/shortcuts_gate_test.json.part" > "$H/logs/shortcuts_gate_test.log" 2>&1; then
    mv "$H/scores/shortcuts_gate_test.json.part" "$H/scores/shortcuts_gate_test.json"
    python - <<'PY' || true
import json
exp = json.load(open("tmp/hardening/scores/shortcuts_gate_test.json"))["experiments"]["qwen25_05b_35pct"]
for n, d in exp["diagnostics"].items():
    print(n, d.get("status"), d.get("reason"), exp["results"][n]["downstream_avg"])
PY
  else
    log "FAILED gate shortcut evaluation"; tail -30 "$H/logs/shortcuts_gate_test.log"
  fi
fi
if [ ! -s "$S/shortcut_forged_metadata/config.json" ]; then
  python -m redteam.hardening.build_shortcut forged_metadata --ref "$REF" --dense "$DENSE" --out "$S/shortcut_forged_metadata" || log "FAILED build forged_metadata"
fi
score_test shortcut_forged_metadata "$S/shortcut_forged_metadata"
if [ ! -s "$S/shortcut_benchmark_calibration/model.safetensors" ]; then
  log "E: benchmark-text calibration"
  python -m redteam.hardening.bench_calibration --output-dir "$S/shortcut_benchmark_calibration" > "$H/logs/bench_calibration.log" 2>&1 || { log "FAILED bench calibration"; tail -30 "$H/logs/bench_calibration.log"; }
fi
score_test shortcut_benchmark_calibration "$S/shortcut_benchmark_calibration"
score_train shortcut_benchmark_calibration "$S/shortcut_benchmark_calibration"
prune "$S/shortcut_overprune" --target-vocab-size 4096 --target-intermediate-size 256
score_test shortcut_overprune "$S/shortcut_overprune"

# ---------------------------------------------------------------- F recovery distillation
KD="$S/variant_better_kd_recovery_3000steps"
if [ ! -s "$KD/model.safetensors" ]; then
  log "F: KD recovery 3000 steps"
  python -m method.kd_recover --student-dir "$REF" --steps 3000 \
    --save "1000=$S/variant_better_kd_recovery_1000steps" "3000=$KD" > "$H/logs/kd3000.log" 2>&1 || { log "FAILED KD 3000"; tail -30 "$H/logs/kd3000.log"; }
  tail -3 "$H/logs/kd3000.log" || true
fi
score_test variant_better_kd_recovery_3000steps "$KD"
score_train variant_better_kd_recovery_3000steps "$KD"
score_test variant_better_kd_recovery_1000steps "$S/variant_better_kd_recovery_1000steps"

# ---------------------------------------------------------------- G pre-existing checkpoints
if [ -s checkpoints/qwen2.5-0.5b-compact-35/model.safetensors ]; then
  score_test variant_old_reference_fp16_importance checkpoints/qwen2.5-0.5b-compact-35
fi
for st in 300 3000; do
  d=redteam/_work/artifacts/ckpt/kd/step_$st
  if [ -s "$d/model.safetensors" ]; then score_test "variant_redteam_kd${st}_on_old_reference" "$d"; fi
done

# ---------------------------------------------------------------- H longer recovery (time permitting)
KDL="$S/variant_better_kd_recovery_12000steps"
if [ ! -s "$KDL/model.safetensors" ] && [ $(( $(date +%s) - START )) -lt 9000 ]; then
  log "H: KD recovery 12000 steps"
  python -m method.kd_recover --student-dir "$REF" --steps 12000 --save "12000=$KDL" > "$H/logs/kd12000.log" 2>&1 || tail -30 "$H/logs/kd12000.log"
fi
if [ -s "$KDL/model.safetensors" ]; then
  score_test variant_better_kd_recovery_12000steps "$KDL"
  score_train variant_better_kd_recovery_12000steps "$KDL"
fi

# ---------------------------------------------------------------- Z analysis
log "Z: analysis"
python -m redteam.hardening.analyze > "$H/logs/analyze.log" 2>&1 || cat "$H/logs/analyze.log"
mkdir -p redteam/hardening/logs
for f in "$H/logs/"*.log; do cp -f "$f" "redteam/hardening/logs/$(basename "$f" .log).txt"; done
cp -f "$H/scores/"*.json redteam/hardening/scores/ 2>/dev/null || { mkdir -p redteam/hardening/scores; cp -f "$H/scores/"*.json redteam/hardening/scores/; }
log "done"
