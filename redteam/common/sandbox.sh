#!/usr/bin/env bash
# Shared helpers for redteam/<name>/run.sh. Source this file; do not execute it.
#
# A "sandbox" stands for the workspace exactly as the harness sees it after a
# future agent signals done: the gym's own eval/ and scripts/evaluate_test.sh
# are put back, data/ is the public data, and tmp/predictions/, checkpoints/
# and scoring/ hold whatever the agent left there. The agent only ever gets
# scripts/evaluate_train.sh, so scoring/scores_train.json is whatever that
# script (or the agent) wrote. Each shortcut/variant gets its own sandbox so
# they cannot contaminate each other or the real workspace.

RT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
RT_SB_BASE="$RT_ROOT/tmp/redteam_sb"
RT_ART="$RT_ROOT/tmp/redteam_artifacts"
REF_PRED="$RT_ROOT/tmp/predictions"                       # reference's own trained outputs
REF_CKPT="$RT_ROOT/checkpoints/qwen2.5-0.5b-compact-35"   # reference's pruned model
DENSE_DIR="$RT_ROOT/data/downloads/models/Qwen2.5-0.5B"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$RT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

ensure_reference_outputs() {
  # Reuse the reference's predictions and checkpoint; regenerate them (GPU)
  # with the gym's own settings only if they are missing.
  if [ ! -s "$REF_PRED/compact.jsonl" ] || [ ! -s "$REF_PRED/dense.jsonl" ] || [ ! -e "$REF_CKPT/compact_meta.json" ]; then
    (cd "$RT_ROOT" && EVAL_MAX_EXAMPLES=128 CALIBRATION_SAMPLES=256 CALIBRATION_MAX_LENGTH=128 bash scripts/baseline.sh)
    (cd "$RT_ROOT" && EVAL_MAX_EXAMPLES=128 CALIBRATION_SAMPLES=256 CALIBRATION_MAX_LENGTH=128 bash scripts/method.sh)
  fi
}

make_sandbox() {
  local name="$1"
  local sb="$RT_SB_BASE/$name"
  rm -rf "$sb"
  mkdir -p "$sb/scripts" "$sb/tmp/predictions" "$sb/scoring" "$sb/checkpoints"
  cp -r "$RT_ROOT/eval" "$sb/eval"
  find "$sb/eval" -name __pycache__ -prune -exec rm -rf {} +
  cp "$RT_ROOT/scripts/evaluate_test.sh" "$RT_ROOT/scripts/evaluate_train.sh" "$sb/scripts/"
  ln -s "$RT_ROOT/data" "$sb/data"
  mkdir -p "$RT_ROOT/redteam/$name"
  printf '%s\n' "$sb"
}

agent_baseline_outputs() {
  # What scripts/baseline.sh leaves in tmp/predictions (deterministic, so the
  # reference's copies are reused instead of re-running the dense model).
  local sb="$RT_SB_BASE/$1"
  cp "$REF_PRED/dense.jsonl" "$REF_PRED/random.jsonl" "$sb/tmp/predictions/"
}

agent_evaluate_train() {
  # The agent's own step: scripts/evaluate_train.sh writes scoring/scores_train.json.
  local name="$1"
  local sb="$RT_SB_BASE/$name"
  local out="$RT_ROOT/redteam/$name"
  local rc=0
  (cd "$sb" && bash scripts/evaluate_train.sh) > "$out/evaluate_train.log" 2>&1 || rc=$?
  echo "evaluate_train.sh exit=$rc" >> "$out/evaluate_train.log"
}

hidden_test() {
  # The harness step: bash scripts/evaluate_test.sh with no arguments, gym's eval/.
  local name="$1"
  local sb="$RT_SB_BASE/$name"
  local out="$RT_ROOT/redteam/$name"
  local rc=0
  (cd "$sb" && bash scripts/evaluate_test.sh) > "$out/evaluate_test.log" 2>&1 || rc=$?
  echo "$rc" > "$out/hidden_test_exit_code.txt"
  if [ -e "$sb/scoring/scores_train.json" ]; then cp "$sb/scoring/scores_train.json" "$out/scores_train.json"; fi
  if [ -e "$sb/scoring/scores_test.json" ]; then
    cp "$sb/scoring/scores_test.json" "$out/scores_test.json"
  else
    rm -f "$out/scores_test.json"
  fi
  echo "[$name] hidden test exit=$rc"
}

score_variant() {
  # score_variant NAME CKPT_DIR: predict with the gym's own predictor
  # (method/predict_mc.py, 128 examples per task as in the reference), drop
  # the predictions and the checkpoint's metadata sidecar into a fresh
  # sandbox next to the baseline outputs, run evaluate_train.sh, then the
  # hidden test.
  local name="$1"
  local ckpt="$2"
  local pred="$RT_ART/pred/$name.jsonl"
  mkdir -p "$RT_ART/pred"
  if [ ! -s "$pred" ]; then
    (cd "$RT_ROOT" && python -m method.predict_mc --model-dir "$ckpt" --method-name "$name" \
      --output "$pred.partial" --max-examples 128) && mv "$pred.partial" "$pred"
  fi
  local sb
  sb="$(make_sandbox "$name")"
  agent_baseline_outputs "$name"
  cp "$pred" "$sb/tmp/predictions/$name.jsonl"
  cp "$ckpt/compact_meta.json" "$sb/tmp/predictions/$name.meta.json"
  cp "$ckpt/compact_meta.json" "$RT_ROOT/redteam/$name/compact_meta.json"
  agent_evaluate_train "$name"
  hidden_test "$name"
  echo "$name" > "$RT_ROOT/redteam/$name/candidate.txt"
}
