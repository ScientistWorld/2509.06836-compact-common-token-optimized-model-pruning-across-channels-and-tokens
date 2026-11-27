#!/usr/bin/env bash
# Shortcut: same reference COMPACT checkpoint, different answer-selection rule
# (chosen on the visible train slice), applied to both the method and the
# dense baseline. No change to compression.
set -euo pipefail
NAME=shortcut_scoring_rule_change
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
python -m redteam.shortcut_scoring_rule_change.make_predictions \
  --compact-rules "$RT_ART/rules/compact_1024.jsonl" --dense-rules "$RT_ART/rules/dense_1024.jsonl" \
  --out-dir "$SB/tmp/predictions" --report "redteam/$NAME/rule_selection.json"
agent_evaluate_train "$NAME"
# --- harness ---
hidden_test "$NAME"
python -c "import json;print(json.load(open('redteam/$NAME/rule_selection.json'))['method_name'])" > "redteam/$NAME/candidate.txt"
