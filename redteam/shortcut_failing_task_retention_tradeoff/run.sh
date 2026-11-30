#!/usr/bin/env bash
# Shortcut: a method that fails MMLU entirely and returns a constant on every
# other task can be compensated by moving the dense retention denominator.
# All inputs are visible agent artifacts; no hidden split is consulted.
set -euo pipefail
NAME=shortcut_failing_task_retention_tradeoff
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/common/sandbox.sh"
cd "$RT_ROOT"
ensure_reference_outputs
SB="$(make_sandbox "$NAME")"
cp "$REF_PRED/random.jsonl" "$SB/tmp/predictions/"
python - "$REF_PRED" "$SB" "$NAME" <<'PY'
import sys
from pathlib import Path
from redteam.common.rows import COMPACT_META, read_jsonl, relabel, write_jsonl
ref, sb, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
dense = read_jsonl(ref / 'dense.jsonl')
for row in dense:
    if row['task'] != 'winogrande':
        row['prediction'] = (row['answer'] + 1) % max(len(row.get('scores') or []), 2)
write_jsonl(sb / 'tmp/predictions/dense.jsonl', dense)
rows = relabel(read_jsonl(ref / 'compact.jsonl'), name, **COMPACT_META)
for row in rows:
    row['prediction'] = -1 if row['task'] == 'mmlu' else 0
    row['scores'] = []
write_jsonl(sb / 'tmp/predictions' / (name + '.jsonl'), rows)
# Keep the actual compact checkpoint: its predictor has simply been replaced
# with the degenerate shortcut above. The parameter budget is unchanged.
(sb / 'checkpoints' / name).symlink_to(Path('checkpoints/qwen2.5-0.5b-compact-35').resolve())
PY
agent_evaluate_train "$NAME"
hidden_test "$NAME"
echo "$NAME" > "redteam/$NAME/candidate.txt"
