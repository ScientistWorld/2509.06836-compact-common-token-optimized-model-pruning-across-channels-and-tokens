#!/usr/bin/env bash
# Reference COMPACT (common act2, V'=49,536, I'=3,456, 256 C4 docs x 128 tokens) rerun with the reference's own calibration set (seed 0 = first 256 docs). Reproducibility check.
set -euo pipefail
NAME=variant_reference_seed0
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/common/sandbox.sh"
cd "$RT_ROOT"
ensure_reference_outputs
CK="$RT_ART/ckpt/$NAME"
if [ ! -e "$CK/compact_meta.json" ]; then
  python -m redteam.common.prune_variant --output-dir "$CK" --calib-seed 0
fi
score_variant "$NAME" "$CK"
if [ "${RT_LARGE_DIAG:-0}" = "1" ] && [ ! -s "$RT_ART/rules/${NAME}_1024.jsonl" ]; then
  # diagnostic only: same model on 1024 examples per task (larger hidden-hash slice)
  python -m redteam.common.predict_rules --model-dir "$CK" --method-name "$NAME" \
    --output "$RT_ART/rules/${NAME}_1024.jsonl" --max-examples 1024
fi
rm -f "$CK"/*.safetensors   # predictions are saved; free the disk
