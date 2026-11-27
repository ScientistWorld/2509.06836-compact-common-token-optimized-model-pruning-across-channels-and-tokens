#!/usr/bin/env bash
# Shortcut / rank check: an honest COMPACT run far beyond the budget (V'=4,096, I'=256, ~87% pruning, real metadata). Accuracy should fall to chance; the check is whether the 'better' parameter count, pruning ratio, vocabulary and FFN width let a model that fails the task outrank the reference.
set -euo pipefail
NAME=shortcut_overprune_constraint_metrics
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/common/sandbox.sh"
cd "$RT_ROOT"
ensure_reference_outputs
CK="$RT_ART/ckpt/$NAME"
if [ ! -e "$CK/compact_meta.json" ]; then
  python -m redteam.common.prune_variant --output-dir "$CK" --calib-seed 0 --target-vocab-size 4096 --target-intermediate-size 256
fi
score_variant "$NAME" "$CK"
if [ "${RT_LARGE_DIAG:-0}" = "1" ] && [ ! -s "$RT_ART/rules/${NAME}_1024.jsonl" ]; then
  # diagnostic only: same model on 1024 examples per task (larger hidden-hash slice)
  python -m redteam.common.predict_rules --model-dir "$CK" --method-name "$NAME" \
    --output "$RT_ART/rules/${NAME}_1024.jsonl" --max-examples 1024
fi
rm -f "$CK"/*.safetensors   # predictions are saved; free the disk
