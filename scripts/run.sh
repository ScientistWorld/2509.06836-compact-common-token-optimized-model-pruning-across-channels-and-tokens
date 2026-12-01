#!/usr/bin/env bash
# Iteration-11 hardening job: reproduces the reference and baselines from the
# final code (scripts/method.sh, scripts/baseline.sh, no-argument
# scripts/evaluate_{train,test}.sh) and then runs the verification variants and
# shortcuts through the hidden test.  Resumable.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
bash redteam/hardening/run_hardening.sh
