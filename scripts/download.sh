#!/usr/bin/env bash
set -euo pipefail

# Estimated download size: ~1.2 GB for Qwen2.5-0.5B plus ~505 MB of benchmark
# and calibration shards. Disk usage after extraction is ~2.1 GB.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
MODEL_DIR="data/downloads/models/Qwen2.5-0.5B"
BENCH_DIR="data/downloads/benchmarks"
CALIB_DIR="data/downloads/calibration"
mkdir -p "$MODEL_DIR" "$BENCH_DIR/hellaswag" "$BENCH_DIR/arc_challenge" "$BENCH_DIR/arc_easy" "$BENCH_DIR/piqa" "$BENCH_DIR/winogrande" "$BENCH_DIR/mmlu_all" "$CALIB_DIR"

hf_get() {
  local repo_type="$1"
  local repo="$2"
  local file="$3"
  local out="$4"
  if [ ! -e "$out" ]; then
    mkdir -p "$(dirname "$out")"
    if [ -n "$repo_type" ]; then
      curl -L --fail "https://huggingface.co/${repo_type}/${repo}/resolve/main/${file}" -o "$out"
    else
      curl -L --fail "https://huggingface.co/${repo}/resolve/main/${file}" -o "$out"
    fi
  fi
}

model_get() {
  local file="$1"
  hf_get "" "Qwen/Qwen2.5-0.5B" "$file" "$MODEL_DIR/$file"
}

model_get config.json
model_get generation_config.json
model_get merges.txt
model_get model.safetensors
model_get tokenizer.json
model_get tokenizer_config.json
model_get vocab.json

hf_get "datasets" "Rowan/hellaswag" "data/validation-00000-of-00001.parquet" "$BENCH_DIR/hellaswag/validation.parquet"
hf_get "datasets" "allenai/ai2_arc" "ARC-Challenge/validation-00000-of-00001.parquet" "$BENCH_DIR/arc_challenge/validation.parquet"
hf_get "datasets" "allenai/ai2_arc" "ARC-Easy/validation-00000-of-00001.parquet" "$BENCH_DIR/arc_easy/validation.parquet"
hf_get "datasets" "winogrande" "winogrande_xl/validation-00000-of-00001.parquet" "$BENCH_DIR/winogrande/validation.parquet"
hf_get "datasets" "cais/mmlu" "all/test-00000-of-00001.parquet" "$BENCH_DIR/mmlu_all/test.parquet"

if [ ! -e "$BENCH_DIR/piqa/physicaliqa-train-dev.zip" ]; then
  curl -L --fail "https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip" -o "$BENCH_DIR/piqa/physicaliqa-train-dev.zip"
fi

if [ ! -e "$CALIB_DIR/c4-train.00000-of-01024.jsonl" ]; then
  tmp="$CALIB_DIR/c4-train.00000-of-01024.json.gz"
  hf_get "datasets" "allenai/c4" "en.noblocklist/c4-train.00000-of-01024.json.gz" "$tmp"
  python - "$tmp" "$CALIB_DIR/c4-train.00000-of-01024.jsonl" <<'PY'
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
