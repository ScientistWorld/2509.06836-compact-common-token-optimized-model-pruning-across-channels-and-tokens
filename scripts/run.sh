#!/usr/bin/env bash
# Iteration-11 hardening follow-up job: rebuilds the reference and baselines from
# the final code (FORCE_REPRUNE=1 scripts/reproduce.sh), checks the hidden-test
# numbers reproduce exactly, runs one longer recovery variant, and writes the
# verification summary.  See redteam/hardening/run_followup.sh.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
bash redteam/hardening/run_followup.sh
