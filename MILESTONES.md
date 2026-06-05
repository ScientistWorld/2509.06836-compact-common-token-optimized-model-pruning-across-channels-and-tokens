# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-05 05:24] - core_claim_plus
- Verified the existing COMPACT reproduction with `python validate.py --compare`.
- Confirmed the expanded six-task Qwen2.5-0.5B 35% compression run supports the core claim beyond the minimum setting.

### [2026-06-05 05:31] - core_claim_plus
- Added an ACT2 importance-mode ablation path for the same vocabulary and FFN-width target.
- Submitting a GPU job to compute the ablation before considering secondary-claim progress.

### [2026-06-05 05:43] - core_claim_plus
- Audited the current workspace after milestone reset.
- Verified that COMPACT is implemented as the paper's rare-token vocabulary pruning plus common-token-weighted FFN channel pruning.
- Confirmed `python validate.py --compare` passes and the existing six-task scores remain plausible against the paper reference.

## Current Status
- `core_claim_plus` is achieved. Work is continuing on an ACT2 ablation that may support `secondary_claims` after the submitted job completes.
