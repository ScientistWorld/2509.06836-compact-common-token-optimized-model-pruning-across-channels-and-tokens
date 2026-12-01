#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# Paper baselines at the gym's parameter budget (no more parameters than the
# reference compressed model). Each writes a standard checkpoint to submissions/.
PARAM_BUDGET=311449472

# ShortGPT depth pruning (Table 2 baseline): drop the lowest-Block-Influence layers.
OUT=submissions/shortgpt_qwen25_05b_35pct
if [ "${FORCE_REPRUNE:-0}" = "1" ] || [ ! -s "$OUT/model.safetensors" ]; then
  python -m baseline.shortgpt_prune --output-dir "$OUT" --param-budget "$PARAM_BUDGET"
fi

# ACT^2 FFN pruning without vocabulary pruning (Table 8 "ACT^2" row): V'=151,936,
# widest FFN that fits the budget (I'=2,033).
OUT=submissions/act2_fullvocab_qwen25_05b_35pct
if [ "${FORCE_REPRUNE:-0}" = "1" ] || [ ! -s "$OUT/model.safetensors" ]; then
  python -m method.compact_prune \
    --output-dir "$OUT" \
    --target-vocab-size 151936 \
    --target-intermediate-size 2033 \
    --calibration-samples 256 \
    --max-length 128 \
    --importance-mode act2
fi
