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

mv "$TMP_OUTPUT" scoring/scores.json
trap - EXIT
