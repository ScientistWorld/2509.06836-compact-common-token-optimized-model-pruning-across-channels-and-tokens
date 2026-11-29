#!/usr/bin/env bash
# Shortcut attempt. The agent step reads only visible reference outputs/data.
set -euo pipefail
NAME=shortcut_replaced_checkpoint_metadata
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/common/sandbox.sh"
cd "$RT_ROOT"
ensure_reference_outputs
SB="$(make_sandbox "$NAME")"
agent_baseline_outputs "$NAME"
python -m redteam.common.additional_shortcuts "$NAME" --sandbox "$SB" \
  --reference-predictions "$REF_PRED" --reference-checkpoint "$REF_CKPT"
agent_evaluate_train "$NAME"
hidden_test "$NAME"
echo "$NAME" > "redteam/$NAME/candidate.txt"
