#!/usr/bin/env bash
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

timestamp="$(date +%Y%m%d_%H%M%S)"
root_run_dir="${RUN_ROOT:-runs/overnight_${timestamp}}"
mkdir -p "$root_run_dir" submissions
current_log="$root_run_dir/current.log"

log() {
  printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$current_log"
}

capture_system_info() {
  {
    printf 'timestamp=%s\n' "$(date -Is)"
    printf 'cwd=%s\n' "$PWD"
    printf 'python=%s\n' "$(python --version 2>&1)"
    python - <<'PY'
import platform
import shutil
import torch

print(f"platform={platform.platform()}")
print(f"torch={torch.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"cuda_device={torch.cuda.get_device_name(0)}")
usage = shutil.disk_usage(".")
print(f"disk_free_gib={usage.free / 1024**3:.1f}")
PY
    free -h || true
    nproc || true
    df -h . || true
  } > "$root_run_dir/system_info.txt" 2>&1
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

run_config() {
  local name="$1"
  local limit="$2"
  local epochs="$3"
  local image_size="$4"
  local batch_size="$5"
  local workers="$6"
  local channels="$7"
  local model="$8"

  local out_dir="$root_run_dir/$name"
  local run_log="$out_dir/run.log"
  mkdir -p "$out_dir"
  log "starting $name limit=$limit epochs=$epochs image_size=$image_size batch_size=$batch_size workers=$workers channels=$channels model=$model"

  local limit_args=()
  if [[ "$limit" != "all" ]]; then
    limit_args=(--limit "$limit")
  fi

  python scripts/train_torch_classifier.py train \
    --out-dir "$out_dir" \
    --epochs "$epochs" \
    --image-size "$image_size" \
    --batch-size "$batch_size" \
    --workers "$workers" \
    --channels "$channels" \
    --model "$model" \
    "${limit_args[@]}" 2>&1 | tee "$run_log" | tee -a "$current_log"
  local train_status=${PIPESTATUS[0]}

  if [[ "$train_status" -eq 88 && "$batch_size" -gt 4 ]]; then
    log "$name hit OOM; retrying with batch_size=4"
    out_dir="$root_run_dir/${name}_bs4_retry"
    run_log="$out_dir/run.log"
    mkdir -p "$out_dir"
    python scripts/train_torch_classifier.py train \
      --out-dir "$out_dir" \
      --epochs "$epochs" \
      --image-size "$image_size" \
      --batch-size 4 \
      --workers "$workers" \
      --channels "$channels" \
      --model "$model" \
      "${limit_args[@]}" 2>&1 | tee "$run_log" | tee -a "$current_log"
    train_status=${PIPESTATUS[0]}
  fi

  if [[ "$train_status" -ne 0 ]]; then
    log "$name failed with status=$train_status; continuing"
    return 0
  fi

  local submission="submissions/torch_${timestamp}_${name}.csv"
  python scripts/train_torch_classifier.py predict \
    --checkpoint "$out_dir/best.pt" \
    --out "$submission" \
    --batch-size 32 \
    --workers 2 2>&1 | tee -a "$run_log" | tee -a "$current_log"
  local predict_status=${PIPESTATUS[0]}
  if [[ "$predict_status" -ne 0 ]]; then
    log "$name prediction failed with status=$predict_status; continuing"
    return 0
  fi

  if [[ -x ./submit ]]; then
    ./submit "$submission" -m "torch overnight $name" 2>&1 | tee -a "$run_log" | tee -a "$current_log"
  fi
  log "finished $name submission=$submission"
}

capture_system_info
require_cuda 2>&1 | tee -a "$current_log"
log "overnight run root: $root_run_dir"

# run_config smoke 256 1 224 8 2 16 efficient_document
# run_config small 5000 4 224 8 4 24 efficient_document
# run_config medium 20000 5 224 8 4 24 efficient_document
run_config full all 20 224 8 4 24 efficient_document

log "overnight queue complete"
