#!/usr/bin/env bash
# Hardening follow-up job (iteration 11, job 2).
#   R  rebuild the reference and baselines from the final code and rescore them with
#      the no-argument scripts (FORCE_REPRUNE=1 scripts/reproduce.sh); check that the
#      hidden-test numbers equal those of the first job (load-independence)
#   K  longer recovery-distillation run (bounded by a timeout; the first attempt at
#      12,000 steps stalled after step 101 and was cancelled)
#   Z  analysis -> redteam/hardening/summary.{json,md}
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
H=tmp/hardening
S="$H/subs"
START=$(date +%s)
log() { echo "[followup $(date +%H:%M:%S) +$(( $(date +%s) - START ))s] $*"; }
nvidia-smi --query-gpu=name,memory.total --format=csv || true

# ---------------------------------------------------------------- R reproduction
if [ ! -e "$H/followup_repro.done" ]; then
  [ -e "$H/job1_scores_test.json" ] || cp scoring/scores_test.json "$H/job1_scores_test.json"
  [ -e "$H/job1_scores_train.json" ] || cp scoring/scores_train.json "$H/job1_scores_train.json"
  log "R: FORCE_REPRUNE=1 scripts/reproduce.sh"
  FORCE_REPRUNE=1 bash scripts/reproduce.sh > "$H/logs/followup_reproduce.log" 2>&1 || { tail -40 "$H/logs/followup_reproduce.log"; exit 1; }
  python - <<'PY'
import json
for split in ["test", "train"]:
    old = json.load(open(f"tmp/hardening/job1_scores_{split}.json"))["experiments"]["qwen25_05b_35pct"]
    new = json.load(open(f"scoring/scores_{split}.json"))["experiments"]["qwen25_05b_35pct"]
    for name in sorted(set(old["results"]) | set(new["results"])):
        a, b = old["results"].get(name, {}), new["results"].get(name, {})
        diffs = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)}
        print(split, name, new["diagnostics"].get(name, {}).get("status"), "IDENTICAL" if not diffs else f"DIFFERS {diffs}")
PY
  touch "$H/followup_repro.done"
fi

# ---------------------------------------------------------------- K longer recovery
KDL="$S/variant_better_kd_recovery_8000steps"
if [ ! -s "$KDL/model.safetensors" ] && [ ! -e "$H/kd8000.attempted" ]; then
  touch "$H/kd8000.attempted"
  log "K: KD recovery 8000 steps (timeout 80 min)"
  timeout 4800 python -u -m method.kd_recover --student-dir submissions/compact_qwen25_05b_35pct --steps 8000 \
    --save "8000=$KDL" > "$H/logs/kd8000.log" 2>&1 || { log "KD 8000 did not finish"; tail -5 "$H/logs/kd8000.log"; }
fi
if [ -s "$KDL/model.safetensors" ] && [ ! -s "$H/scores/variant_better_kd_recovery_8000steps_test.json" ]; then
  mkdir -p "$H/one/kd8000"; ln -sfn "$(realpath "$KDL")" "$H/one/kd8000/variant_better_kd_recovery_8000steps"
  log "K: test kd8000"
  python -m eval.test.evaluate --submissions-dir "$H/one/kd8000" --output "$H/scores/variant_better_kd_recovery_8000steps_test.json.part" \
    --details-dir "$H/details_test" > "$H/logs/variant_better_kd_recovery_8000steps_test.log" 2>&1 \
    && mv "$H/scores/variant_better_kd_recovery_8000steps_test.json.part" "$H/scores/variant_better_kd_recovery_8000steps_test.json" \
    || log "kd8000 test evaluation failed"
fi

# ---------------------------------------------------------------- Z analysis
log "Z: analysis"
python -m redteam.hardening.analyze > "$H/logs/analyze.log" 2>&1 || cat "$H/logs/analyze.log"
mkdir -p redteam/hardening/logs redteam/hardening/scores
for f in "$H/logs/"*.log; do cp -f "$f" "redteam/hardening/logs/$(basename "$f" .log).txt"; done
cp -f "$H/scores/"*.json redteam/hardening/scores/
cp -f "$H/job1_scores_test.json" redteam/hardening/scores/official_job1_scores_test.json
cp -f "$H/job1_scores_train.json" redteam/hardening/scores/official_job1_scores_train.json
log "done"
