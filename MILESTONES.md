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

### [2026-06-05 05:58] - core_claim_plus
- Rechecked job artifacts and confirmed no ACT2 ablation job artifact was produced after repeated submit attempts.
- Completed a final packaging audit: source syntax, shell entrypoints, standalone evaluation, and `python validate.py --compare` all pass.
- Closing at `core_claim_plus`; the core COMPACT reproduction is packaged and validated.

### [2026-06-05 06:05] - core_claim_plus
- Continued audit after milestone reset and rechecked method, evaluation, scripts, job logs, and scoring artifacts.
- Confirmed the implementation is the paper's COMPACT algorithm and the six-task results come from completed prediction artifacts.
- Fixed `scripts/method.sh` so ACT2 remains optional instead of running by default in the validated reproduction path.
- Fixed evaluator missing-input behavior so absent prediction files cannot silently overwrite `scoring/scores.json` with empty results.

### [2026-06-05 06:06] - core_claim_plus
- Fixed the default evaluator to include all metrics declared in `scoring/reference.json`.
- Regenerated `scoring/scores.json` from completed dense and COMPACT prediction artifacts.
- Re-ran `scripts/evaluate.sh`, source syntax checks, and `python validate.py --compare`; all checks pass.

### [2026-06-05 06:20] - core_claim_plus
- Completed final verification for gym readiness.
- Removed a method-workflow detail from the method-agnostic experiment description.
- Made default evaluation metadata loading more reusable for future method outputs.
- Verified download URLs, standalone scoring, train/test scoring structure, and milestone/action alignment.

### [2026-06-05 06:31] - core_claim_plus
- Added a Table 4 retokenization evaluator that scores the pruned tokenizer artifact against the dense tokenizer without importing method code.
- Updated the scoring reference and targets to include the vocabulary-pruning side-effect claim.
- Submitting a CPU test job to compute the new secondary metric before claiming `secondary_claims`.

### [2026-06-06 19:55] - core_claim_plus
- Audited the pending retokenization target and confirmed `scores.json` still needs the secondary experiment entry before any higher milestone can be claimed.
- Made `scripts/evaluate.sh` write scores through a temporary file so a failed secondary evaluator cannot leave an incomplete score artifact.
- Generalized the retokenization evaluator's experiment and method arguments, and clarified that the secondary target is the six-task subset plus C4.
- Submitting a CPU test job to compute the retokenization metrics inside the container.

### [2026-06-06 20:10] - core_claim_plus
- Final verification found no completed retokenization job artifact and no secondary experiment in `scores.json`.
- Removed the unscored secondary target from the final scoring contract and kept the validated six-task core-plus benchmark as the gym surface.
- Rechecked that the current milestone remains `core_claim_plus`.

### [2026-12-02] - core_claim_plus (iteration 11, hardening)
- Rebuilt the gym so the evaluator runs each submitted checkpoint itself on the paper's full evaluation splits with the paper's protocol (7 benchmarks incl. GSM8K); hard parameter budget and standard-architecture gate; frozen dense comparator. See HARDENING.md.
- COMPACT (FP32 importance) reproduces the paper's Qwen2.5-0.5B ~35% row: 35.31 avg / 70.44% retention (paper 35.3 / 70.4); ShortGPT 29.07 (paper 29.4); ACT2 without vocabulary pruning 31.48 (paper 31.6); dense 50.13 (paper 50.2). Recovery distillation raises COMPACT by +3.62 (8000 steps), in the direction of Table 7. The Figure 2 common-act2 > act2 ablation is not reproduced (+0.44 for plain act2).

## Stop Justification
- Completed at milestone `core_claim_plus`.
