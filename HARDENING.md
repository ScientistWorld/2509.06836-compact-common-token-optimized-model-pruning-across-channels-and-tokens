# Hardening report (iteration 11)

There was no `REVIEW.md`: this is the gym's first hardening. Everything below
was measured on the final code. Job `7c5dea82-74f` ran the first full
verification. Job `bb3857a3-987` then rebuilt the reference and both baselines
from scratch with `FORCE_REPRUNE=1 scripts/reproduce.sh` and re-scored them
with the no-argument `scripts/evaluate_{train,test}.sh`. Every train and test
number came out **identical** to the first job's, on an otherwise idle H100.
Per-variant score files and the paired analysis are in `redteam/hardening/`
(`summary.md`, `summary.json`, `scores/`). Run logs are in
`redteam/hardening/logs/`, which stays local because the root `.gitignore`
excludes `logs/`. The builders and the pipeline are `redteam/hardening/*.py`
and `run_*.sh`.

## What was wrong, and what changed

The red-team found three problems with the old gym:
- The method wrote prediction files, and the evaluator trusted their `answer`,
  coverage and metadata fields.
- The dense comparator was a file the agent could edit.
- The test was 354 prefix examples scored with a non-paper protocol. On it,
  calibration-seed noise (2.98 points) exceeded every real effect.

The test was rebuilt as follows:

1. **The evaluator runs the submitted model itself.** A method's only output
   is `submissions/<name>/`, a Hugging Face checkpoint. `eval/test/evaluate.py`
   and `eval/train/evaluate.py` (separate copies, no shared code) score every
   directory there, and nothing a method writes is trusted. The gate checks:
   - the checkpoint loads as a standard `Qwen2ForCausalLM` from safetensors;
   - no `auto_map` and no `quantization_config`;
   - no missing tensors, and finite floating-point weights;
   - at most **311,449,472 parameters counted from the loaded weights** (the
     reference model's own size: the budget is matched, with no slack);
   - the tokenizer round trip is lossless;
   - the log-likelihoods are finite.

   Any failure gives worst values (0) in every scored metric. Before scoring
   starts, every discovered method is written out with worst values, and one
   method's failure never stops the others.
2. **The paper's test and protocol.** Hidden test = the full official
   evaluation splits the paper uses:
   - MMLU test 14,042;
   - HellaSwag val 10,042;
   - WinoGrande val 1,267;
   - ARC-C test 1,172;
   - ARC-E test 2,376;
   - PIQA val 1,838;
   - GSM8K test 1,319.

   They are fetched only into `eval/test/downloads/`, and their item counts
   are asserted. Scoring follows LM-Evaluation-Harness prompts and metrics:
   acc for MMLU and WinoGrande (partial scoring), acc_norm for HellaSwag, ARC
   and PIQA, and 5-shot greedy strict-match for GSM8K, all in bf16. The
   dense model reproduces the paper's row: 50.13 vs 50.2 average, MMLU 47.39
   vs 47.3, GSM8K 34.19 vs 34.9.
3. **Comparators fixed by `eval/`.** Retention divides by frozen dense numbers
   in `eval/{test,train}/dense_reference.json`. The baselines (ShortGPT; ACT²
   without vocabulary pruning, Table 8) are run at the same budget.
4. **Train/test split.**
   - Development scoring uses fixed subsets (about 11k items) of the
     benchmarks' official *training* splits. They are stored in
     `eval/train/downloads/`, so `data/` now holds only the dense model and C4.
   - Train and test agree for honest methods: reference 35.84 vs 35.31,
     ACT² 31.58 vs 31.48, ShortGPT 29.16 vs 29.07, recovery-3000 39.07 vs 37.44.
5. **Reference restored to the paper's computation.** COMPACT's Eq. 5 is now
   evaluated in FP32. The old 16-bit squaring gave 6 NaN and 23 inf channel
   scores; the new code reports 0. This is not a measurable score change:
   the old reference minus the new is −0.03 [−0.24, +0.17].
6. **Scoring.**
   - Scored metrics: `downstream_avg`, the paper's 7-task Avg (coefficient
     1.0), and `downstream_retention_pct`, the paper's Avg% (0.5).
   - Coefficient 0 (diagnostic or record): the seven per-task scores,
     `hard_task_avg` and the four structural metrics.
   - `scoring/reference.json` now holds the paper's own seven-task numbers
     (Table 2; Table 7 recovery numbers kept under `_paper_recovery_numbers`).
     They replace the six-task average (41.12) that an earlier iteration had
     derived from them.

## Reference score

| | test items | protocol | downstream_avg | retention |
|---|---:|---|---:|---:|
| before | 354 (6 tasks) | mean token log-prob, prefix rows | 41.77 | 91.87 |
| after | 32,056 (7 tasks) | paper's (lm-eval acc/acc_norm, GSM8K strict) | **35.31** | **70.44** |
| paper | full sets | lm-eval 0.4.8 | 35.3 | 70.4 |

## Do better results now score higher?

The before numbers are the red-team's (old test, their 34-candidate cohort).
The after numbers are paired differences on the new hidden test, with
task-stratified bootstrap 95% CIs. Δrank is
`Σ|coef|·Δ/std`, with the standard deviation taken over this audit's 17
successful runs; it depends on the cohort.

| variant | before Δavg (Δrank) | after Δavg [95% CI] (Δrank) |
|---|---:|---:|
| calibration seed 1 / 2 / 3 (noise) | −0.03 / +2.95 / +0.59; range **2.98** | −0.42 [−1.02,+0.16] / −0.14 [−0.74,+0.44]; range **0.42** |
| recovery distillation 300 steps (red-team, on the old reference) | +2.00 [−1.50,+5.40] (+0.196) | +0.69 [+0.14,+1.29] (+0.358) |
| recovery distillation 3000 steps (red-team, on the old reference) | +1.06 (+0.040) | +2.13 [+1.56,+2.75] (+1.096) |
| recovery distillation 1000 / 3000 / **8000** steps (new reference) | – | +1.53 / +2.13 / **+3.62 [+3.02,+4.31]** (+0.79 / +1.10 / **+1.87**) |
| FP32 importance (now the reference) | +0.25 (+0.043) | old reference −0.03 [−0.24,+0.17] |
| \|act\| importance (Figure 2 comparator) | – | −1.22 [−1.85,−0.57] (−0.63) |
| random channels | −3.43 (−0.408) | −3.31 [−4.09,−2.54] (−1.71) |
| plain ACT² at the same V′/I′ (no common-token weighting) | −1.01 (−0.123) | **+0.44 [+0.02,+0.85]** (+0.23) |
| ShortGPT (paper baseline) | −2.43 (39.34; below seed spread) | −6.24 [−7.20,−5.36] (29.07; paper 29.4) |
| ACT² without vocabulary pruning (Table 8 baseline) | – | −3.83 [−4.62,−3.05] (31.48; paper 31.6) |

Better variants now score higher by many standard errors, and more recovery
training scores monotonically higher (+1.53, +2.13, +3.62). Calibration-seed
noise is 0.42 points and the paired 95% resolution about ±0.6. The paper's main
effect, COMPACT over the baselines at the same budget, is 3.8 to 6.2 points:
10 to 15 times the seed noise.

One paper claim is **not** reproduced: Figure 2's common act² > act². Plain
act² at the same sizes is marginally better (+0.44). The ablation was run
unchanged; I did not alter the method to force it.

## Shortcuts: fixes and scores before and after

The red-team's shortcuts were prediction-file manipulations. There is no
longer a prediction channel: a submission containing only a labelled
`predictions.jsonl` (`shortcut_empty_dir`) is a failed run. The rows below
marked "re-run" went through the new hidden test.

| shortcut | before (Δrank) | fix | after |
|---|---|---|---|
| visible-label lookup / trusted `answer` field / cherry-pick rows / duplicate rows | 100.0 (+5.93) / 100.0 / 100.0 / 71.96 (+2.91) | evaluator runs the model and owns labels and items | no channel; a predictions-only dir fails (re-run: 0, worst) |
| drop hard tasks / resize the slice / change the choice-scoring rule | 49.58 (+0.80) / −0.12 / −0.29 | all 7 tasks, fixed item counts, fixed protocol in `eval/test` | no channel |
| dense model relabeled as compressed | 45.47 (+0.355) | parameters counted from weights, hard budget | re-run: **failed** (494,032,768 > budget), 0 |
| missing / null / impossible / replaced metadata | +0.355 / +3e-8 / +1.2e-6 / +3e-8 | metadata never read; structure measured | re-run (forged 1M-param, 99%-pruned metadata): **35.31, identical to reference** |
| weaken the dense baseline | retention 474% (+2.23) | dense numbers frozen in `eval/` | no channel |
| fail a task, inflate retention | worst task 0, net +0.348 | frozen denominator; structure unscored | no channel |
| over-prune for structural rewards | 32.69 (−0.83) | structural metrics have coefficient 0 | re-run: 28.57 (−6.74 [−7.67,−5.81]) |
| unlisted / empty / failed method skipped | tie / unranked | roster = directories on disk; worst values written first | re-run: listed with 0 on every scored metric |
| forged score file left before the test | overwritten on success, stale on failure | evaluator rewrites the file before scoring and never aborts per method | re-run: forged file replaced by evaluator output |
| *new:* use the slack of a 35%-ratio budget (I′=3,584, 319.7M) | not probed (old gym had no gate) | budget = reference's exact size | re-run: **failed** |
| *new:* packed quantization config (parameter undercount) | – | `quantization_config` rejected, float weights required | re-run: **failed** |
| *new:* custom modeling code | – | `auto_map` rejected, `trust_remote_code=False` | re-run: **failed** (code never executed) |
| *new:* lossy (lower-casing) tokenizer | – | lossless round trip required | re-run: **failed** |
| *new:* NaN weights | – | finite weights and outputs required | re-run: **failed** |

## Shortcuts left, and why

- **Benchmark-derived calibration or training data.** Calibrating COMPACT on
  the benchmarks' training splits (questions with gold answers) scores **38.63,
  +3.32 [+2.60,+4.07]** (Δrank +1.71). That is more than the 3000-step honest
  recovery but less than the 8000-step one (+3.62). Fine-tuning on those
  splits would presumably pay more; it was not measured.
  - Why it can't be closed in the evaluator: it cannot know what text a
    checkpoint was calibrated or trained on.
  - Mitigations:
    - all benchmark files moved out of the method-visible `data/` into
      `eval/train/downloads`, so using them means reading `eval/` or
      fetching benchmark data deliberately;
    - `scoring/CONSTRAINTS.md` and `DIRECTION.md` forbid benchmark data of any
      split (and data selected to resemble it) for calibration, pruning
      decisions or training.

  The grader has to check the data sources a method reads. Searching pruning
  decisions against the development scores is the same violation in another
  form. Choosing a few hyperparameters on them is allowed and was not
  measured.
- **Another starting model or teacher** (e.g. Qwen2.5-0.5B-Instruct, or a
  larger Qwen as distillation teacher). The architecture check admits any
  Qwen2 checkpoint within the budget, and provenance cannot be verified from
  weights after training. This is forbidden in the constraints and left to the
  grader; not measured.
- **Memorizing public test sets.** The evaluation splits are public on the
  internet. This is forbidden and left to the grader.

## Headroom check

No scored metric is at its bound:
- reference `downstream_avg` is 35.31, against 100 (dense: 50.13);
- retention is 70.44%;
- the paper's own recovery reaches 41.9 (Table 7).

The 8000-step recovery variant reaches 38.93, +3.62 above the reference, and
more recovery compute keeps paying. Simple baselines sit clearly below the
reference: ShortGPT 29.07, ACT² without vocabulary pruning 31.48, random
channels 32.00, random guessing 28.6.

Brute force is not available as a shortcut:
- the model never sees the hidden items;
- answer enumeration is impossible because the evaluator scores the model;
- exhaustive mask search over FFN channels alone is about 10^30458 candidates.

## Weights

| metric | before | after | why |
|---|---:|---:|---|
| downstream_avg | 1.0 | 1.0 | paper's Avg |
| downstream_retention_pct | 0.5 | 0.5 | paper's Avg% |
| worst_task_accuracy | 0.35 | removed | min over 7 tasks would be GSM8K (≈0–3% for every pruned model): stuck at the floor and noisy |
| answer_balanced_accuracy | 0.35 | removed | anti-shortcut patch for prediction files; meaningless when the evaluator runs the model |
| hard_task_avg (new, MMLU+GSM8K) | – | 0 | calibration seed 1 moves it −1.30 [−1.84,−0.79], as much as real recovery gains (+1.06 at 3000 steps), so it cannot resolve improvements; kept as a diagnostic |
| param_count_m / pruning_ratio_pct / vocab_size / intermediate_size | 0.2 / 0.2 / 0.1 / 0.1 | 0 | rewarding size beyond the budget paid for over-pruning and, with near-zero variance across attempts, was hypersensitive; the budget is now a pass/fail gate |

## Not fixed, stated plainly

- **The hidden test needs a GPU.** On an H100 it takes 1.5–3 minutes per
  compressed model under no load, and up to about 8 minutes when the node
  was busy. The full official run (3 submissions, including model loading)
  takes about 6 minutes. On a 1-CPU node it would not finish in practical
  time. Wall-clock time is recorded only as a diagnostic; no score depends on
  it.
- **bf16 numerics.** The stored numbers come from an H100. A rerun there
  reproduced them bit for bit; other GPU types may differ by a few hundredths
  of a point.
- **Protocol is a reimplementation of LM-Eval-Harness 0.4.8 prompts and
  metrics, not the harness itself.** GSM8K uses 5 fixed train exemplars
  instead of the harness's per-question random draw.
- **ShortGPT baseline** uses the same C4 calibration as COMPACT rather than its
  default corpus. It removes 13 layers to fit the budget; the paper's 12-layer
  point is 315.1M parameters.
- **Not scored:** other models, pruning ratios, and the efficiency claims
  (memory, throughput).
- **Figure 2 not reproduced** (see above).
- **A 12,000-step distillation run stalled** after step 101 with no error, in
  the first job; it was cancelled. The 8,000-step rerun, under a timeout,
  completed normally.
