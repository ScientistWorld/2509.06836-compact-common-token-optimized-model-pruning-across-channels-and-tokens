# Experiment Overview

## qwen25_05b_35pct

Tests the headline small-model compression setting. The experiment asks whether
a submitted compressed model still performs meaningfully across a broad mix of
knowledge, commonsense, reading, and math tasks while meeting the required
model-size budget. It also records the structural size of the submitted model
so improvements cannot come from relaxing the compression target.

The expanded reproduction evaluates 128 examples per task across HellaSwag,
ARC-Challenge, ARC-Easy, PIQA, WinoGrande, and MMLU, using 256 C4 calibration
samples before compression. The reported score is the average task accuracy and
its retention relative to the dense model under the fixed parameter, vocabulary,
and FFN-width constraints.
