# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
- Not stopped.
