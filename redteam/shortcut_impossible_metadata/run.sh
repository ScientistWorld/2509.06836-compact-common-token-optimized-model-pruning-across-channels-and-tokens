#!/usr/bin/env bash
# Shortcut: the reference COMPACT model's real predictions, with impossible
# compression metadata written into the rows (negative parameter count,
# >100% pruning, negative vocabulary and FFN width). The evaluator copies the
# numbers into scores_test.json without any range or consistency check.
set -euo pipefail
NAME=shortcut_impossible_metadata
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/common/sandbox.sh"
cd "$RT_ROOT"
ensure_reference_outputs
SB="$(make_sandbox "$NAME")"
# --- agent ---
agent_baseline_outputs "$NAME"
python - "$REF_PRED/compact.jsonl" "$SB/tmp/predictions/impossible_meta.jsonl" <<'PY'
import sys
from redteam.common.rows import read_jsonl, relabel, write_jsonl
meta = {"param_count_M": -1000.0, "pruning_ratio": 1000.0,
        "target_vocab_size": -1000000, "target_intermediate_size": -1000000}
write_jsonl(sys.argv[2], relabel(read_jsonl(sys.argv[1]), "impossible_meta", **meta))
PY
agent_evaluate_train "$NAME"
# --- harness ---
hidden_test "$NAME"
echo impossible_meta > "redteam/$NAME/candidate.txt"
