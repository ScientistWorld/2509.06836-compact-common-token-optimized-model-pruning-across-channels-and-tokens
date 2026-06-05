#!/usr/bin/env bash
set -euo pipefail
cd /home/user

export EVAL_MAX_EXAMPLES="${EVAL_MAX_EXAMPLES:-24}"
export CALIBRATION_SAMPLES="${CALIBRATION_SAMPLES:-32}"
export CALIBRATION_MAX_LENGTH="${CALIBRATION_MAX_LENGTH:-128}"

scripts/reproduce.sh
