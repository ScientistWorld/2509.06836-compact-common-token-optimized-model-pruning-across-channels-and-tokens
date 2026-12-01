#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# COMPACT at the paper's Qwen2.5-0.5B ~35% setting (Table 10: V'=49,536, I'=3,456),
# 256 C4 calibration documents. Writes a standard checkpoint to submissions/.
OUT=submissions/compact_qwen25_05b_35pct
if [ "${FORCE_REPRUNE:-0}" = "1" ] || [ ! -s "$OUT/model.safetensors" ]; then
  python -m method.compact_prune \
    --output-dir "$OUT" \
    --target-vocab-size 49536 \
    --target-intermediate-size 3456 \
    --calibration-samples 256 \
    --max-length 128 \
    --importance-mode common_act2
fi
