#!/usr/bin/env bash
set -euo pipefail
cd /home/user

export EVAL_MAX_EXAMPLES="${EVAL_MAX_EXAMPLES:-24}"
export CALIBRATION_SAMPLES="${CALIBRATION_SAMPLES:-32}"
export CALIBRATION_MAX_LENGTH="${CALIBRATION_MAX_LENGTH:-128}"

scripts/reproduce.sh
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

# Example: train a model
python method/train.py --epochs 10 --lr 0.001

# Example: evaluate
bash scripts/evaluate.sh checkpoints/best.pt
