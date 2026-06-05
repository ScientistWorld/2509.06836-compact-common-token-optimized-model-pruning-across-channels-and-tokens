#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

python -m eval.test.evaluate_predictions \
  --predictions tmp/predictions/*.jsonl \
  --train-scores scoring/scores_train.json \
  --output scoring/scores_test.json
