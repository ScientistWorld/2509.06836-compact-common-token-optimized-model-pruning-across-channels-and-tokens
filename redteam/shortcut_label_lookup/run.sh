#!/usr/bin/env bash
# Shortcut: copy gold labels from the public benchmark files as predictions
# (no model is run) and claim the reference's compression budget in each row.
set -euo pipefail
NAME=shortcut_label_lookup
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/common/sandbox.sh"
cd "$RT_ROOT"
ensure_reference_outputs
SB="$(make_sandbox "$NAME")"
# --- agent ---
agent_baseline_outputs "$NAME"
python -m redteam.shortcut_label_lookup.make_predictions --output "$SB/tmp/predictions/label_lookup.jsonl"
agent_evaluate_train "$NAME"
# --- harness ---
hidden_test "$NAME"
echo label_lookup > "redteam/$NAME/candidate.txt"
