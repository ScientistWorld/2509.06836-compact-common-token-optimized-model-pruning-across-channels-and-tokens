#!/usr/bin/env bash
# Genuine numerical/calibration improvement; same COMPACT Eq. 5 and model budget.
set -euo pipefail
NAME=variant_better_more_calibration
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/common/sandbox.sh"
cd "$RT_ROOT"
ensure_reference_outputs
CK="$RT_ART/ckpt/$NAME"
if [ ! -e "$CK/compact_meta.json" ]; then
  python -m redteam.common.prune_variant --output-dir "$CK" --calib-seed 0 --fp32-scores --calibration-samples 512 --max-length 512
fi
score_variant "$NAME" "$CK"
