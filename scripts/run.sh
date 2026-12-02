#!/usr/bin/env bash
# End-to-end reproduction of the reference (run on a 1-GPU node after
# scripts/download.sh): rebuild the COMPACT reference and the paper baselines
# from scratch and score them with the train and hidden-test evaluators.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
FORCE_REPRUNE=1 bash scripts/reproduce.sh
