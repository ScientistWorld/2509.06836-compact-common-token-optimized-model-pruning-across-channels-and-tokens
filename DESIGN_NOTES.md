# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. Train calls `eval.train.evaluate_predictions` and writes `scoring/scores_train.json`; test calls `eval.test.evaluate_predictions` and writes `scoring/scores_test.json`.
- Confirmed the evaluators read method prediction artifacts from `tmp/predictions/*.jsonl` plus sidecar/checkpoint metadata. They do not regenerate the pruning method inline.
- Grepped for forbidden paper-agreement metric names in `scoring/reference.json`, `eval/train`, and `eval/test`; none were present.
- Grepped for train/test cross-import leakage. The only `eval.train` / `eval.test` references are the two wrapper scripts invoking their own modules.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both train/test evaluation scripts.

## Changed

- Replaced the train slice's parity split with a stable 0-49 hash bucket split and marked it `mc_prediction_hash_v2_public_train`.
- Changed the held-out test selector so it excludes the public train rows and then uses a separate hidden test salt, marked `mc_prediction_hash_v2_hidden_nontrain`. This reduces the risk that a future agent can infer the exact held-out slice from the visible train splitter.
- Added `worst_task_accuracy` to both train and test scoring. This catches methods that improve the aggregate by overfitting easy tasks or sacrificing a task.
- Added `answer_balanced_accuracy` to both train and test scoring. This catches answer-prior and majority-label shortcuts within each task.
- Updated `scoring/reference.json` with the two new metrics and added required descriptions to every metric with a nonzero coefficient. Existing paper-method result values were left unchanged.

## Runtime Concerns For Runner Iteration

- The default prediction generation currently uses `EVAL_MAX_EXAMPLES=32` unless overridden. After the train/test split, some task/answer buckets can be small, so the runner should watch variance in `worst_task_accuracy` and `answer_balanced_accuracy`. If variance is too high, increase `EVAL_MAX_EXAMPLES` in the job configuration rather than changing the scoring procedure.
- `answer_balanced_accuracy` is only as stable as the held-out examples' answer-label coverage. It should not saturate for shortcut methods, but the runner should inspect whether any task has only one answer label in a slice at the chosen example count.
- The test evaluator requires `scoring/scores_train.json` so it can score exactly the methods seen in train. The final hidden run should execute train scoring before test scoring.
