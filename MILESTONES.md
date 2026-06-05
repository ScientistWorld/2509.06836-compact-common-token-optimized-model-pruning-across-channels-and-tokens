# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-05 04:36] - none
- Read the COMPACT paper and identified the core algorithm: rare-token vocabulary pruning plus common-token weighted ACT2 FFN channel pruning.
- Implemented the reproduction environment and downloaded Qwen2.5-0.5B, benchmark shards, and C4 calibration text.
- Prepared the first compute job to run dense baseline scoring, COMPACT pruning, pruned-model scoring, and evaluation.

### [2026-06-05 04:47] - method_runs
- The first compute job executed the COMPACT implementation end to end: dense scoring, common-token ACT2 collection, FFN/vocabulary pruning, pruned-model scoring, and score generation.
- The job failed after scoring because stale shell-template commands tried to run a nonexistent `method/train.py`; those tails have been removed from all entry-point scripts.
- The run exposed that Qwen2.5-0.5B tied embeddings were accidentally untied during vocabulary pruning, reducing the measured pruning ratio. The pruning code now preserves tied embeddings before the next verification run.

### [2026-06-05 05:00] - core_claim
- The corrected compute job completed with exit code 0.
- COMPACT pruned Qwen2.5-0.5B to 311.45M parameters with 36.96% pruning, vocab size 49,536, and FFN intermediate size 3,456, matching the paper's 35% target constraints.
- On the reduced four-task evaluation slice, dense Qwen2.5-0.5B scored 43.75 average and COMPACT scored 32.29 average, for 73.81% retention versus the paper's 70.4% reported retention.

### [2026-06-05 05:04] - core_claim
- A larger verification job completed with the paper's 256 C4 calibration samples and 128 examples per downstream task.
- The final tracked score is dense 47.27 average versus COMPACT 38.48 average, for 81.40% retention.
- The compressed model remains at 311.45M parameters and 36.96% pruning, so the quality gain did not come from relaxing the paper's compression constraints.

## Stop Justification
- Reached `core_claim` with a reusable environment, validated scores, and a completed larger verification run. Higher milestones would require adding more paper settings, such as the full seven-task evaluation suite, additional compression ratios, or additional model families.
