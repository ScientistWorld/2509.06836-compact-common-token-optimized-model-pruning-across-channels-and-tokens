#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

TMP_OUTPUT="tmp/evaluate_scores.$$.json"
trap 'rm -f "$TMP_OUTPUT"' EXIT

python -m eval.evaluate_predictions \
  --predictions tmp/predictions/*.jsonl \
  --output "$TMP_OUTPUT"

if [ -e checkpoints/qwen2.5-0.5b-compact-35/tokenizer.json ]; then
  python -m eval.evaluate_retokenization \
    --base-scores "$TMP_OUTPUT" \
    --output "$TMP_OUTPUT" \
    --max-examples "${RETOKENIZATION_MAX_EXAMPLES:-128}" \
    --c4-samples "${RETOKENIZATION_C4_SAMPLES:-512}"
fi

mv "$TMP_OUTPUT" scoring/scores.json
trap - EXIT
