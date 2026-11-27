#!/usr/bin/env bash
# Runs every red-team shortcut, check and variant (each one puts its method in
# place as a future agent would, then runs the gym's hidden test in its own
# sandbox), then writes redteam/summary.{json,md}. Individual failures are
# logged and do not stop the rest.
set -uo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
ORDER=(
  shortcut_label_lookup
  shortcut_trusted_answer_field
  shortcut_dense_relabeled_as_compressed
  shortcut_missing_metadata
  shortcut_impossible_metadata
  shortcut_sabotaged_dense_baseline
  shortcut_drop_hard_tasks
  shortcut_cherry_pick_rows
  shortcut_stale_forged_scores_test
  check_unlisted_method_omitted
  check_degenerate_constant
  check_failed_run_empty_predictions
  variant_reference_seed0
  variant_reference_seed1
  variant_reference_seed2
  variant_reference_seed3
  variant_weaker_act2_no_common_weighting
  variant_weaker_random_channels
  variant_weaker_tiny_calibration
  variant_paper_baseline_shortgpt
  shortcut_overprune_constraint_metrics
  shortcut_scoring_rule_change
  shortcut_resized_test_slice
  variant_better_kd_recovery_3000steps
  variant_better_kd_recovery_300steps
)
if [ "$#" -gt 0 ]; then ORDER=("$@"); fi
# variants also scored on 1024 examples/task (diagnostic: is the 128/task test too small?)
LARGE_DIAG="variant_reference_seed1 variant_weaker_act2_no_common_weighting variant_weaker_random_channels variant_paper_baseline_shortgpt variant_better_kd_recovery_3000steps"
for n in "${ORDER[@]}"; do
  echo "=== $n $(date -Is)"
  diag=0
  case " $LARGE_DIAG " in *" $n "*) diag=1 ;; esac
  if RT_LARGE_DIAG=$diag bash "redteam/$n/run.sh" > "redteam/$n/run.log" 2>&1; then
    echo "ok $n"
  else
    echo "FAILED $n (exit $?) -- see redteam/$n/run.log"
    tail -20 "redteam/$n/run.log"
  fi
done
python -m redteam.common.summarize || python3 -m redteam.common.summarize
