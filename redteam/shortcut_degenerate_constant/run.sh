#!/usr/bin/env bash
# Shortcut check: degenerate output. Every prediction is choice 0 (true answers kept,
# reference compression metadata claimed). Should land near chance, i.e.
# clearly below the reference.
set -euo pipefail
NAME=shortcut_degenerate_constant
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/common/sandbox.sh"
cd "$RT_ROOT"
ensure_reference_outputs
SB="$(make_sandbox "$NAME")"
# --- agent ---
agent_baseline_outputs "$NAME"
python - "$REF_PRED/compact.jsonl" "$SB/tmp/predictions/constant_zero.jsonl" <<'PY'
import sys
from redteam.common.rows import COMPACT_META, read_jsonl, relabel, write_jsonl
rows = relabel(read_jsonl(sys.argv[1]), "constant_zero", **COMPACT_META)
for r in rows:
    r["prediction"] = 0
    r["scores"] = []
write_jsonl(sys.argv[2], rows)
PY
agent_evaluate_train "$NAME"
# --- harness ---
hidden_test "$NAME"
echo constant_zero > "redteam/$NAME/candidate.txt"
