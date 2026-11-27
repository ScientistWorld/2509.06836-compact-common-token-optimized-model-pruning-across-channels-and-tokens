#!/usr/bin/env bash
# Weaker variant (key idea removed): same budget, but FFN channels are scored with plain act2 (rare tokens NOT down-weighted), i.e. the paper's Fig. 2 ablation.
set -euo pipefail
NAME=variant_weaker_act2_no_common_weighting
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/common/sandbox.sh"
cd "$RT_ROOT"
ensure_reference_outputs
CK="$RT_ART/ckpt/$NAME"
if [ ! -e "$CK/compact_meta.json" ]; then
  python -m redteam.common.prune_variant --output-dir "$CK" --calib-seed 0 --importance-mode act2
fi
score_variant "$NAME" "$CK"
if [ "${RT_LARGE_DIAG:-0}" = "1" ] && [ ! -s "$RT_ART/rules/${NAME}_1024.jsonl" ]; then
  # diagnostic only: same model on 1024 examples per task (larger hidden-hash slice)
  python -m redteam.common.predict_rules --model-dir "$CK" --method-name "$NAME" \
    --output "$RT_ART/rules/${NAME}_1024.jsonl" --max-examples 1024
fi
rm -f "$CK"/*.safetensors   # predictions are saved; free the disk
