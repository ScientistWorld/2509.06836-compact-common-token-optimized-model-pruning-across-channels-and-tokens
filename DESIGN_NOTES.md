# Train/Test Evaluation Design Notes

Current design (iteration 11; the earlier prediction-file hash split was
replaced, see HARDENING.md):

- Methods submit checkpoints to `submissions/<name>/`. `scripts/evaluate_train.sh`
  (`eval/train/evaluate.py`) and `scripts/evaluate_test.sh` (`eval/test/evaluate.py`)
  enumerate that directory, run every checkpoint themselves, and write
  `scoring/scores_train.json` / `scoring/scores_test.json`. No arguments, no
  method names hardcoded; the two evaluators are independent copies.
- Train slice: fixed, evenly spaced subsets of the benchmarks' official training
  splits (MMLU validation 1,531; HellaSwag, WinoGrande, ARC-E, PIQA 2,000 each;
  ARC-C train 1,119; GSM8K train 500 after the five exemplars), stored in
  `eval/train/downloads`.
- Test slice: the full official evaluation splits (MMLU test, HellaSwag val,
  WinoGrande val, ARC-C/E test, PIQA val, GSM8K test; 32,056 items), only in
  `eval/test/downloads`; item counts are asserted.
- Contract gate, scoring protocol and failure handling are identical on both
  sides; dense comparators are frozen per side in `dense_reference.json`.
