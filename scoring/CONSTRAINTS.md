# Scientist Constraints

## Model

Use Qwen2.5-0.5B as the dense starting point. The benchmark is about improving
compression of this small pretrained model, not gaining quality by switching to
a larger or instruction-tuned model.

## Compression Budget

Submissions must target the same compression regime as the core reproduction:
about 35% parameter pruning, around 311M parameters, vocabulary size 49,536,
and FFN intermediate size 3,456. Minor implementation-level rounding is
acceptable only if the reported metrics make the deviation explicit.

## Data

Use the same evaluation tasks and splits as the benchmark environment. Do not
train on evaluation examples. If calibration or recovery data is used, it must
be documented and must not contain task test labels.

## Evaluation

Report both benefit and constraint metrics. A higher downstream score is not a
valid improvement if it is achieved by using a larger model, a materially lower
compression ratio, the original vocabulary size, or the original FFN
intermediate size.

## Compliance Checklist

- [ ] Dense starting model is Qwen2.5-0.5B.
- [ ] Final model is evaluated on the benchmark's six multiple-choice task subset.
- [ ] Report includes downstream average and retention.
- [ ] Report includes parameter count and pruning ratio.
- [ ] Report includes final vocabulary size and FFN intermediate size.
- [ ] Evaluation examples and labels are not used for training or calibration.
