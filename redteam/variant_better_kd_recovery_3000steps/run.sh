#!/usr/bin/env bash
# Better variant (more training): the reference COMPACT checkpoint, structure
# unchanged (V'=49,536, I'=3,456, 311.45M params), followed by recovery via
# knowledge distillation from the dense model on public C4 text (no benchmark
# data). One 3000-step run (8 x 512 tokens per step, ~12M tokens, cosine LR
# 3e-5) saves checkpoints at step 300 and step 3000; this folder scores the
# step-3000 checkpoint.
set -euo pipefail
NAME=variant_better_kd_recovery_3000steps
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/common/sandbox.sh"
cd "$RT_ROOT"
ensure_reference_outputs
KD="$RT_ART/ckpt/kd"
if [ ! -e "$KD/step_3000/compact_meta.json" ]; then
  python -m redteam.common.kd_recover --student-dir "$REF_CKPT" --teacher-dir "$DENSE_DIR" \
    --output-dir "$KD" --steps 3000 --save-at 300 3000 2>&1 | tee "redteam/$NAME/kd_train.log"
fi
score_variant "$NAME" "$KD/step_3000"
if [ "${RT_LARGE_DIAG:-0}" = "1" ] && [ ! -s "$RT_ART/rules/${NAME}_1024.jsonl" ]; then
  # diagnostic only: same model on 1024 examples per task (larger hidden-hash slice)
  python -m redteam.common.predict_rules --model-dir "$KD/step_3000" --method-name "$NAME" \
    --output "$RT_ART/rules/${NAME}_1024.jsonl" --max-examples 1024
fi
