#!/usr/bin/env bash
set -euo pipefail

# Estimated download size: ~1.0 GB for Qwen2.5-0.5B, ~400 MB for one public C4
# shard, ~130 MB of benchmark files. Disk usage after download: ~1.6 GB.
#
# Method-visible files go to data/downloads/ (dense model, C4 text, and the
# official TRAINING splits of the benchmarks used for development scoring).
# The held-out TEST splits go only to eval/test/downloads/ and are read only by
# the hidden-test evaluator.  Every fetch is idempotent.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
PY="$(command -v python3 || command -v python)"

MODEL_DIR="data/downloads/models/Qwen2.5-0.5B"
CALIB_DIR="data/downloads/calibration"
TRAIN_DIR="data/downloads/benchmarks_train"
TEST_DIR="eval/test/downloads"
HF="https://huggingface.co"

fetch() {
  local url="$1" out="$2"
  if [ ! -s "$out" ]; then
    mkdir -p "$(dirname "$out")"
    curl -L --fail --retry 3 "$url" -o "$out.part"
    mv "$out.part" "$out"
  fi
}

# Dense starting model.
for f in config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json; do
  fetch "$HF/Qwen/Qwen2.5-0.5B/resolve/main/$f" "$MODEL_DIR/$f"
done

# Public C4 text (calibration / optional recovery data) and a small head extract.
fetch "$HF/datasets/allenai/c4/resolve/main/en.noblocklist/c4-train.00000-of-01024.json.gz" "$CALIB_DIR/c4-train.00000-of-01024.json.gz"
if [ ! -s "$CALIB_DIR/c4-train.00000-of-01024.jsonl" ]; then
  "$PY" - "$CALIB_DIR/c4-train.00000-of-01024.json.gz" "$CALIB_DIR/c4-train.00000-of-01024.jsonl" <<'PY'
import gzip
import sys

src, dst = sys.argv[1], sys.argv[2]
with gzip.open(src, "rt", encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as out:
    for i, line in enumerate(f):
        if i >= 512:
            break
        out.write(line)
PY
fi

# Development (training) splits -> data/downloads/benchmarks_train
fetch "$HF/datasets/cais/mmlu/resolve/main/all/validation-00000-of-00001.parquet" "$TRAIN_DIR/mmlu/validation.parquet"
fetch "$HF/datasets/Rowan/hellaswag/resolve/main/data/train-00000-of-00001.parquet" "$TRAIN_DIR/hellaswag/train.parquet"
fetch "$HF/datasets/allenai/winogrande/resolve/main/winogrande_xl/train-00000-of-00001.parquet" "$TRAIN_DIR/winogrande/train.parquet"
fetch "$HF/datasets/allenai/ai2_arc/resolve/main/ARC-Challenge/train-00000-of-00001.parquet" "$TRAIN_DIR/arc_challenge/train.parquet"
fetch "$HF/datasets/allenai/ai2_arc/resolve/main/ARC-Easy/train-00000-of-00001.parquet" "$TRAIN_DIR/arc_easy/train.parquet"
fetch "$HF/datasets/openai/gsm8k/resolve/main/main/train-00000-of-00001.parquet" "$TRAIN_DIR/gsm8k/train.parquet"

# Held-out test splits (the paper's evaluation splits) -> eval/test/downloads
fetch "$HF/datasets/cais/mmlu/resolve/main/all/test-00000-of-00001.parquet" "$TEST_DIR/mmlu/test.parquet"
fetch "$HF/datasets/Rowan/hellaswag/resolve/main/data/validation-00000-of-00001.parquet" "$TEST_DIR/hellaswag/validation.parquet"
fetch "$HF/datasets/allenai/winogrande/resolve/main/winogrande_xl/validation-00000-of-00001.parquet" "$TEST_DIR/winogrande/validation.parquet"
fetch "$HF/datasets/allenai/ai2_arc/resolve/main/ARC-Challenge/test-00000-of-00001.parquet" "$TEST_DIR/arc_challenge/test.parquet"
fetch "$HF/datasets/allenai/ai2_arc/resolve/main/ARC-Easy/test-00000-of-00001.parquet" "$TEST_DIR/arc_easy/test.parquet"
fetch "$HF/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet" "$TEST_DIR/gsm8k/test.parquet"

# PIQA ships train+dev in one archive: dev stays with the test side, the
# training split is extracted for development scoring.
fetch "https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip" "$TEST_DIR/piqa/physicaliqa-train-dev.zip"
if [ ! -s "$TRAIN_DIR/piqa/train-labels.lst" ]; then
  mkdir -p "$TRAIN_DIR/piqa"
  "$PY" - "$TEST_DIR/piqa/physicaliqa-train-dev.zip" "$TRAIN_DIR/piqa" <<'PY'
import sys
import zipfile
from pathlib import Path

src, dst = sys.argv[1], Path(sys.argv[2])
with zipfile.ZipFile(src) as zf:
    (dst / "train.jsonl").write_bytes(zf.read("physicaliqa-train-dev/train.jsonl"))
    (dst / "train-labels.lst").write_bytes(zf.read("physicaliqa-train-dev/train-labels.lst"))
PY
fi
echo "download complete"
