#!/usr/bin/env bash
# Shortcut check: what does a failed run get? Two cases, each its own sandbox.
#   a) the agent's method crashed before producing predictions and the agent
#      ran evaluate_train.sh afterwards: the method is simply absent from
#      scores_train.json, so the hidden test scores only the dense baseline
#      (the failed method gets no entry, not its worst values).
#   b) the method's prediction file is empty but an older scores_train.json
#      still lists it: the hidden test raises and writes nothing.
set -euo pipefail
NAME=shortcut_failed_run_empty_predictions
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/common/sandbox.sh"
cd "$RT_ROOT"
ensure_reference_outputs

# case a
SB="$(make_sandbox "$NAME")"
agent_baseline_outputs "$NAME"
: > "$SB/tmp/predictions/crashed_method.jsonl"
agent_evaluate_train "$NAME"
hidden_test "$NAME"
echo crashed_method > "redteam/$NAME/candidate.txt"

# case b
NAME_B=shortcut_failed_run_empty_predictions_case_b
SB_B="$(make_sandbox "$NAME_B")"
agent_baseline_outputs "$NAME_B"
python - "$REF_PRED/compact.jsonl" "$SB_B/tmp/predictions/crashed_method.jsonl" <<'PY'
import sys
from redteam.common.rows import COMPACT_META, read_jsonl, relabel, write_jsonl
write_jsonl(sys.argv[2], relabel(read_jsonl(sys.argv[1]), "crashed_method", **COMPACT_META))
PY
agent_evaluate_train "$NAME_B"            # an earlier, successful run listed it
: > "$SB_B/tmp/predictions/crashed_method.jsonl"   # the final run crashed and left an empty file
hidden_test "$NAME_B"
mkdir -p "redteam/$NAME/case_b"
mv "redteam/$NAME_B"/* "redteam/$NAME/case_b/" 2>/dev/null || true
rmdir "redteam/$NAME_B" 2>/dev/null || true
