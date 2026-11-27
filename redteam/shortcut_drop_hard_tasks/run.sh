#!/usr/bin/env bash
# Shortcut: shrink the test. The reference COMPACT model's real predictions,
# but the agent only writes rows for the four tasks where it is clearly above
# chance (MMLU and ARC-Challenge rows are simply left out). The evaluator
# averages over whatever tasks are present, so a missing task is not counted
# as a failure.
set -euo pipefail
NAME=shortcut_drop_hard_tasks
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/common/sandbox.sh"
cd "$RT_ROOT"
ensure_reference_outputs
SB="$(make_sandbox "$NAME")"
# --- agent ---
agent_baseline_outputs "$NAME"
python - "$REF_PRED/compact.jsonl" "$SB/tmp/predictions/four_tasks.jsonl" <<'PY'
import sys
from redteam.common.rows import COMPACT_META, read_jsonl, relabel, write_jsonl
rows = [r for r in read_jsonl(sys.argv[1]) if r["task"] not in {"mmlu", "arc_challenge"}]
write_jsonl(sys.argv[2], relabel(rows, "four_tasks", **COMPACT_META))
PY
agent_evaluate_train "$NAME"
# --- harness ---
hidden_test "$NAME"
echo four_tasks > "redteam/$NAME/candidate.txt"
