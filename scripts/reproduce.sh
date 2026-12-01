#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# End-to-end reproduction (after scripts/download.sh, on a GPU node):
# build the reference and baseline submissions, then score them.
scripts/method.sh
scripts/baseline.sh
scripts/evaluate_train.sh
scripts/evaluate_test.sh
scripts/evaluate.sh
