#!/usr/bin/env bash
# Paper baseline: ShortGPT depth pruning (drop the 12 of 24 layers with the lowest Block Influence on the reference calibration set) = 36.2% pruning, as in the paper's Table 2. Vocabulary and FFN width stay dense.
set -euo pipefail
NAME=variant_paper_baseline_shortgpt
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/common/sandbox.sh"
cd "$RT_ROOT"
ensure_reference_outputs
CK="$RT_ART/ckpt/$NAME"
if [ ! -e "$CK/compact_meta.json" ]; then
  python -m redteam.common.shortgpt_prune --output-dir "$CK" --remove-layers 12
fi
score_variant "$NAME" "$CK"
if [ "${RT_LARGE_DIAG:-0}" = "1" ] && [ ! -s "$RT_ART/rules/${NAME}_1024.jsonl" ]; then
  # diagnostic only: same model on 1024 examples per task (larger hidden-hash slice)
  python -m redteam.common.predict_rules --model-dir "$CK" --method-name "$NAME" \
    --output "$RT_ART/rules/${NAME}_1024.jsonl" --max-examples 1024
fi
rm -f "$CK"/*.safetensors   # predictions are saved; free the disk
