# Verification Report

## Initial Assessment

The workspace started at milestone `core_claim_plus`. That milestone is
justified: the method code implements the paper's structured compression
procedure, completed GPU jobs produced dense and compressed prediction
artifacts, and the reproduced six-task result supports the core compression
claim under parameter, vocabulary, and FFN-width constraints.

## Issues Found

- Minor: `reference.json`, `TARGETS.md`, and `EXPERIMENTS.md` included an
  unscored retokenization target, but `scores.json` contained only the validated
  core benchmark.
- Minor: `.gitignore` had a duplicate broad `data/downloads/` rule that
  conflicted with the intended placeholder-file exception.
- Minor: `briefing/evaluation.md` did not state the JSONL prediction output
  contract for future methods.
- Cosmetic: root `README.md`, `manifest.json`, and trajectory files are
  system-managed in this environment and appear dirty in the working tree; they
  were not changed as part of the gym contents.

## Fixes Applied

- Removed the unscored retokenization experiment and evaluator from the final
  scoring surface, restored the primary experiment weight to `1.0`, and updated
  progress/checklist notes accordingly.
- Removed the duplicate `data/downloads/` ignore rule and tracked
  `data/downloads/.gitkeep`; fetched data and model files remain ignored.
- Added the prediction JSONL output contract to `briefing/evaluation.md`.
- Verified every URL in `scripts/download.sh` with `curl -I -L --max-time 15`;
  all returned HTTP 200.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`,
  `scripts/evaluate_test.sh`, Python syntax checks, and
  `python validate.py --compare`; all passed.

## Final Judgment

The workspace is ready to serve as a research gym for the validated core-plus
benchmark. Improve-mode agents can build from the existing method and artifacts.
From-scratch agents can use the problem definition, data loaders, and evaluator
without importing `method/`. The final scoring contract measures both the
benefit metric and compression constraints, and it does not reward matching the
paper's numbers as an objective.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: GSM8K generation, retokenization, and ablation claims are not
  included in the final scored benchmark.

## Superseded (iteration 11)

The workspace described above was rebuilt during hardening; see `HARDENING.md`
for the current evaluation design, verification runs and results.
