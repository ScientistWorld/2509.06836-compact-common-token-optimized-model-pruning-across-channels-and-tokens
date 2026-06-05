#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

python -m eval.evaluate_predictions \
  --predictions tmp/predictions/*.jsonl \
  --output scoring/scores.json

if [ -e checkpoints/qwen2.5-0.5b-compact-35/tokenizer.json ]; then
  python -m eval.evaluate_retokenization \
    --base-scores scoring/scores.json \
    --output scoring/scores.json \
    --max-examples "${RETOKENIZATION_MAX_EXAMPLES:-128}" \
    --c4-samples "${RETOKENIZATION_C4_SAMPLES:-512}"
fi
