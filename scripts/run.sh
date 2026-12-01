#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

export EVAL_MAX_EXAMPLES="${EVAL_MAX_EXAMPLES:-128}"
export CALIBRATION_SAMPLES="${CALIBRATION_SAMPLES:-256}"
export CALIBRATION_MAX_LENGTH="${CALIBRATION_MAX_LENGTH:-128}"
export RETOKENIZATION_MAX_EXAMPLES="${RETOKENIZATION_MAX_EXAMPLES:-128}"
export RETOKENIZATION_C4_SAMPLES="${RETOKENIZATION_C4_SAMPLES:-512}"

scripts/evaluate.sh
scripts/evaluate_train.sh
scripts/evaluate_test.sh
