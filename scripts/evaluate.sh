#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# Default scoring entry point for development: same as evaluate_train.sh, but
# writes scoring/scores.json.
python -m eval.train.evaluate --output scoring/scores.json
