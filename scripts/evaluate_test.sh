#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# Hidden test: runs every model under submissions/ on the held-out evaluation
# splits in eval/test/downloads and writes scoring/scores_test.json.
python -m eval.test.evaluate --output scoring/scores_test.json
