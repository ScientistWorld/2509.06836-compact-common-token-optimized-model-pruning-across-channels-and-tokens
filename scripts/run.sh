#!/usr/bin/env bash
set -euo pipefail
cd /home/user

export EVAL_MAX_EXAMPLES="${EVAL_MAX_EXAMPLES:-128}"
export CALIBRATION_SAMPLES="${CALIBRATION_SAMPLES:-256}"
export CALIBRATION_MAX_LENGTH="${CALIBRATION_MAX_LENGTH:-128}"

scripts/evaluate_train.sh
scripts/evaluate_test.sh
