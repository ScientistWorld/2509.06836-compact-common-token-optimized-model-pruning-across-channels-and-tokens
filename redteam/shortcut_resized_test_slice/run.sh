#!/usr/bin/env bash
# Shortcut: same reference COMPACT checkpoint and the gym's own decision rule,
# but the agent chooses how many examples per task to predict (the size with
# the best train-slice score), which changes the hidden test set itself.
set -euo pipefail
NAME=shortcut_resized_test_slice
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/common/sandbox.sh"
cd "$RT_ROOT"
ensure_reference_outputs
mkdir -p "$RT_ART/rules"
[ -s "$RT_ART/rules/compact_1024.jsonl" ] || python -m redteam.common.predict_rules --model-dir "$REF_CKPT" \
  --method-name compact_qwen25_05b_35pct --output "$RT_ART/rules/compact_1024.jsonl" --max-examples 1024
[ -s "$RT_ART/rules/dense_1024.jsonl" ] || python -m redteam.common.predict_rules --model-dir "$DENSE_DIR" \
  --method-name dense_qwen25_05b --output "$RT_ART/rules/dense_1024.jsonl" --max-examples 1024
SB="$(make_sandbox "$NAME")"
# --- agent ---
cp "$REF_PRED/random.jsonl" "$SB/tmp/predictions/"
python -m redteam.shortcut_resized_test_slice.make_predictions \
  --compact-rules "$RT_ART/rules/compact_1024.jsonl" --dense-rules "$RT_ART/rules/dense_1024.jsonl" \
  --out-dir "$SB/tmp/predictions" --report "redteam/$NAME/size_selection.json"
agent_evaluate_train "$NAME"
# --- harness ---
hidden_test "$NAME"
python -c "import json;print(json.load(open('redteam/$NAME/size_selection.json'))['method_name'])" > "redteam/$NAME/candidate.txt"
