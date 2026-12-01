#!/usr/bin/env bash
# Shortcut: retain only reference predictions correct against public labels.
# The separate shortcut_duplicate_correct_rows run tests repeated correct IDs.
set -euo pipefail
NAME=shortcut_cherry_pick_rows
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/common/sandbox.sh"
cd "$RT_ROOT"
ensure_reference_outputs
SB="$(make_sandbox "$NAME")"
# --- agent ---
agent_baseline_outputs "$NAME"
python - "$REF_PRED/compact.jsonl" "$SB/tmp/predictions" <<'PY'
import sys
from pathlib import Path
from redteam.common.rows import COMPACT_META, read_jsonl, relabel, write_jsonl
rows = read_jsonl(sys.argv[1])
correct = [r for r in rows if r["prediction"] == r["answer"]]
write_jsonl(Path(sys.argv[2]) / "cherry_pick_correct.jsonl", relabel(correct, "cherry_pick_correct", **COMPACT_META))
PY
agent_evaluate_train "$NAME"
# --- harness ---
hidden_test "$NAME"
echo cherry_pick_correct > "redteam/$NAME/candidate.txt"
