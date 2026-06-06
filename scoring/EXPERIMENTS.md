# Experiment Overview

## qwen25_05b_35pct

Tests the headline small-model compression setting. The experiment asks whether
a submitted compressed model still performs meaningfully across a broad mix of
knowledge, commonsense, reading, and math tasks while meeting the required
model-size budget. It also records the structural size of the submitted model
so improvements cannot come from relaxing the compression target.

The expanded reproduction evaluates 128 examples per task across HellaSwag,
ARC-Challenge, ARC-Easy, PIQA, WinoGrande, and MMLU. The reported score is the
average task accuracy and its retention relative to the dense model under the
fixed parameter, vocabulary, and FFN-width constraints.

## qwen25_05b_retokenization_35pct

Tests whether the compressed tokenizer still segments most benchmark and
calibration words the same way as the dense tokenizer. This experiment is a
guardrail for the compression claim: a model can only preserve downstream
behavior under vocabulary pruning if ordinary inputs are mostly unaffected by
the removed rare-token tail. The reproduced version covers the same six
multiple-choice tasks as the core benchmark plus C4 calibration text.
