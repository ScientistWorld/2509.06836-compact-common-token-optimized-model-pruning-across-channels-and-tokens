#!/usr/bin/env bash
set -euo pipefail
cd /home/user

python -m baseline.random_baseline \
  --output tmp/predictions/random.jsonl \
  --max-examples "${EVAL_MAX_EXAMPLES:-32}"

python -m method.predict_mc \
  --model-dir data/downloads/models/Qwen2.5-0.5B \
  --method-name dense_qwen25_05b \
  --output tmp/predictions/dense.jsonl \
  --max-examples "${EVAL_MAX_EXAMPLES:-32}"
