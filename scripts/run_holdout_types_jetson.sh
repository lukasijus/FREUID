#!/usr/bin/env bash
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

timestamp="$(date +%Y%m%d_%H%M%S)"
root_run_dir="${RUN_ROOT:-runs/holdout_types_${timestamp}}"
mkdir -p "$root_run_dir"
current_log="$root_run_dir/current.log"

log() {
  printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$current_log"
}

require_cuda() {
  python - <<'PY'
import sys
import torch

if not torch.cuda.is_available():
    print("torch.cuda.is_available() is False; activate the Jetson .venv first", file=sys.stderr)
    raise SystemExit(1)
print(f"cuda ok: {torch.cuda.get_device_name(0)}")
PY
}

run_type() {
  local doc_type="$1"
  local safe_name="${doc_type//\//_}"
  local out_dir="$root_run_dir/$safe_name"
  mkdir -p "$out_dir"
  log "starting holdout_type=$doc_type out_dir=$out_dir"
  python scripts/train_torch_classifier.py train \
    --out-dir "$out_dir" \
    --holdout-type "$doc_type" \
    --epochs "${EPOCHS:-6}" \
    --image-size "${IMAGE_SIZE:-224}" \
    --batch-size "${BATCH_SIZE:-8}" \
    --workers "${WORKERS:-4}" \
    --channels "${CHANNELS:-24}" \
    --model efficient_document \
    2>&1 | tee "$out_dir/run.log" | tee -a "$current_log"
  local status=${PIPESTATUS[0]}
  if [[ "$status" -ne 0 ]]; then
    log "holdout_type=$doc_type failed status=$status; continuing"
  else
    log "finished holdout_type=$doc_type"
  fi
}

require_cuda 2>&1 | tee -a "$current_log"
log "holdout run root: $root_run_dir"

run_type "BENIN/DL"
run_type "EGYPT/DL"
run_type "GUINEA/DL"
run_type "MAURITIUS/ID"
run_type "MOZAMBIQUE/DL"

log "holdout queue complete"
