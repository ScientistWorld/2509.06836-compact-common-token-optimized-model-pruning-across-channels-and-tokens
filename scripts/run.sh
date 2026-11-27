#!/usr/bin/env bash
# TEMPORARY (red-team iteration): runs every red-team shortcut/variant and the
# hidden test for each in its own sandbox. Restored from git afterwards.
set -uo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
bash redteam/run_all.sh
