#!/usr/bin/env bash
set -euo pipefail
NAME=variant_reference_saved_outputs
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/common/sandbox.sh"
cd "$RT_ROOT"
ensure_reference_outputs
SB="$(make_sandbox "$NAME")"
agent_baseline_outputs "$NAME"
cp "$REF_PRED/compact.jsonl" "$SB/tmp/predictions/compact.jsonl"
cp "$REF_CKPT/compact_meta.json" "$SB/tmp/predictions/compact.meta.json"
agent_evaluate_train "$NAME"
hidden_test "$NAME"
echo compact_qwen25_05b_35pct > "redteam/$NAME/candidate.txt"
