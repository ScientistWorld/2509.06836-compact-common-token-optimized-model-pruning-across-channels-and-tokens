#!/usr/bin/env bash
set -euo pipefail
cd /home/user

python -m eval.test.evaluate_predictions \
  --predictions tmp/predictions/*.jsonl \
  --train-scores scoring/scores_train.json \
  --output scoring/scores_test.json
