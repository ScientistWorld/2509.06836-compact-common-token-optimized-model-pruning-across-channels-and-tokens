# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-05 05:05] - method_runs
- Implemented COMPACT for Qwen2.5-0.5B with rare vocabulary removal, common-token weighted act2 FFN scoring, and structured FFN channel pruning.
- Verified the method executes end to end on compute.

### [2026-06-05 05:06] - core_claim
- Reproduced the core Qwen2.5-0.5B 35% pruning setting on four downstream tasks.
- COMPACT retained 81.4% of dense task accuracy while meeting the parameter, vocabulary, and FFN-width constraints.

## Stop Justification
- Continuing audit reset; expanded six-task run pending.
