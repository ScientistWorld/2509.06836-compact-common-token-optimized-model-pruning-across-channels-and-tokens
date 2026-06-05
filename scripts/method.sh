#!/usr/bin/env bash
set -euo pipefail
cd /home/user

python -m method.compact_prune \
  --model-dir data/downloads/models/Qwen2.5-0.5B \
  --output-dir checkpoints/qwen2.5-0.5b-compact-35 \
  --target-vocab-size 49536 \
  --target-intermediate-size 3456 \
  --calibration-samples "${CALIBRATION_SAMPLES:-64}" \
  --max-length "${CALIBRATION_MAX_LENGTH:-128}"

python -m method.predict_mc \
  --model-dir checkpoints/qwen2.5-0.5b-compact-35 \
  --method-name compact_qwen25_05b_35pct \
  --output tmp/predictions/compact.jsonl \
  --max-examples "${EVAL_MAX_EXAMPLES:-32}"
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

# TODO: run the paper's method
# TODO: call scripts/evaluate.sh to score
