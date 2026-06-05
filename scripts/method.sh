#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

if [ "${FORCE_REPRUNE:-0}" = "1" ] || [ ! -e checkpoints/qwen2.5-0.5b-compact-35/compact_meta.json ]; then
  python -m method.compact_prune \
    --model-dir data/downloads/models/Qwen2.5-0.5B \
    --output-dir checkpoints/qwen2.5-0.5b-compact-35 \
    --target-vocab-size 49536 \
    --target-intermediate-size 3456 \
    --calibration-samples "${CALIBRATION_SAMPLES:-64}" \
    --max-length "${CALIBRATION_MAX_LENGTH:-128}" \
    --importance-mode common_act2
fi

python -m method.predict_mc \
  --model-dir checkpoints/qwen2.5-0.5b-compact-35 \
  --method-name compact_qwen25_05b_35pct \
  --output tmp/predictions/compact.jsonl \
  --max-examples "${EVAL_MAX_EXAMPLES:-32}"

# Optional ablation for secondary-claim work. The default reproduction path
# stays limited to the validated dense-vs-COMPACT core benchmark.
if [ "${RUN_ACT2_ABLATION:-0}" = "1" ]; then
  if [ "${FORCE_REPRUNE:-0}" = "1" ] || [ ! -e checkpoints/qwen2.5-0.5b-act2-35/compact_meta.json ]; then
    python -m method.compact_prune \
      --model-dir data/downloads/models/Qwen2.5-0.5B \
      --output-dir checkpoints/qwen2.5-0.5b-act2-35 \
      --target-vocab-size 131584 \
      --target-intermediate-size 2304 \
      --calibration-samples "${CALIBRATION_SAMPLES:-64}" \
      --max-length "${CALIBRATION_MAX_LENGTH:-128}" \
      --importance-mode act2
  fi

  python -m method.predict_mc \
    --model-dir checkpoints/qwen2.5-0.5b-act2-35 \
    --method-name act2_qwen25_05b_35pct \
    --output tmp/predictions/act2.jsonl \
    --max-examples "${EVAL_MAX_EXAMPLES:-32}"
fi
