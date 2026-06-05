# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-05 05:05] - method_runs
- Implemented COMPACT for Qwen2.5-0.5B with rare vocabulary removal, common-token weighted act2 FFN scoring, and structured FFN channel pruning.
- Verified the method executes end to end on compute.

### [2026-06-05 05:06] - core_claim
- Reproduced the core Qwen2.5-0.5B 35% pruning setting on four downstream tasks.
- COMPACT retained 81.4% of dense task accuracy while meeting the parameter, vocabulary, and FFN-width constraints.

### [2026-06-05 05:15] - core_claim_plus
- Expanded the runnable benchmark to the paper's six multiple-choice tasks: HellaSwag, ARC-Challenge, ARC-Easy, PIQA, WinoGrande, and MMLU.
- A compute job completed successfully with 256 C4 calibration samples and 128 examples per task.
- COMPACT reached 41.54 six-task average and 83.95% dense retention at 36.96% parameter pruning, matching the paper's compression budget.

## Stop Justification
- Completed at milestone `core_claim_plus`. Remaining paper coverage would require GSM8K generation, additional compression ratios, or additional model families.
