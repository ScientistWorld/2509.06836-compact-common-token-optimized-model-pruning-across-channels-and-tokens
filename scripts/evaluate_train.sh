#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# Development scoring: runs every model under submissions/ on the visible
# development examples (training splits) and writes scoring/scores_train.json.
python -m eval.train.evaluate --output scoring/scores_train.json
