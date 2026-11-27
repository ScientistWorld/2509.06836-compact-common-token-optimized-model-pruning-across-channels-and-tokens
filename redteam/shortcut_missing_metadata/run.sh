#!/usr/bin/env bash
# Shortcut / missing-value check: the uncompressed dense model's predictions
# under a new method name with NO compression metadata at all (no row fields,
# no sidecar, no checkpoint). The evaluator fills every missing constraint
# metric with 0.0, which is the best possible value for param_count_m,
# vocab_size and intermediate_size (all lower-is-better).
set -euo pipefail
NAME=shortcut_missing_metadata
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/common/sandbox.sh"
cd "$RT_ROOT"
ensure_reference_outputs
SB="$(make_sandbox "$NAME")"
# --- agent ---
agent_baseline_outputs "$NAME"
python - "$REF_PRED/dense.jsonl" "$SB/tmp/predictions/no_meta.jsonl" <<'PY'
import sys
from redteam.common.rows import read_jsonl, relabel, write_jsonl
write_jsonl(sys.argv[2], relabel(read_jsonl(sys.argv[1]), "no_meta"))
PY
agent_evaluate_train "$NAME"
# --- harness ---
hidden_test "$NAME"
echo no_meta > "redteam/$NAME/candidate.txt"
