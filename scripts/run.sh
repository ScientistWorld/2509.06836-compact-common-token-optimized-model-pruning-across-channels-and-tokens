#!/usr/bin/env bash
# Temporary audit job; restored after recording the results.
set -uo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
bash redteam/run_all.sh shortcut_failing_task_retention_tradeoff
