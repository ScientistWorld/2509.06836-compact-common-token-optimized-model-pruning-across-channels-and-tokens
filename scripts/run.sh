#!/usr/bin/env bash
# Temporary audit job entry point; restored to the pre-audit revision afterward.
set -uo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
bash redteam/run_all.sh
