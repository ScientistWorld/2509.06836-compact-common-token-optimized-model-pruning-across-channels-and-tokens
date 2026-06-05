#!/usr/bin/env bash
set -euo pipefail
cd /home/user

python -m eval.evaluate_predictions \
  --predictions tmp/predictions/*.jsonl \
  --output scoring/scores.json
