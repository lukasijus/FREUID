#!/usr/bin/env bash
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

timestamp="$(date +%Y%m%d_%H%M%S)"
root_run_dir="${RUN_ROOT:-runs/pretrained_holdout_${timestamp}}"
mkdir -p "$root_run_dir"
current_log="$root_run_dir/current.log"

log() {
  printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$current_log"
}

require_tv_env() {
  python - <<'PY'
import sys
import torch

try:
    import torchvision
except Exception as exc:
    print(f"torchvision import failed: {exc}", file=sys.stderr)
    raise SystemExit(1)

if not torch.cuda.is_available():
    print("torch.cuda.is_available() is False; activate .venv-tv first", file=sys.stderr)
    raise SystemExit(1)
print(f"cuda ok: {torch.cuda.get_device_name(0)}")
print(f"torchvision ok: {torchvision.__version__}")
PY
}

run_type() {
  local doc_type="$1"
  local safe_name="${doc_type//\//_}"
  local model="${MODEL:-torchvision_efficientnet_b0}"
  local out_dir="$root_run_dir/${safe_name}_${model}"
  mkdir -p "$out_dir"
  log "starting holdout_type=$doc_type model=$model out_dir=$out_dir"
  python scripts/train_torch_classifier.py train \
    --out-dir "$out_dir" \
    --holdout-type "$doc_type" \
    --epochs "${EPOCHS:-4}" \
    --image-size "${IMAGE_SIZE:-224}" \
    --batch-size "${BATCH_SIZE:-8}" \
    --workers "${WORKERS:-4}" \
    --model "$model" \
    --pretrained \
    --lr "${LR:-0.0001}" \
    2>&1 | tee "$out_dir/run.log" | tee -a "$current_log"
  local status=${PIPESTATUS[0]}
  if [[ "$status" -ne 0 ]]; then
    log "holdout_type=$doc_type model=$model failed status=$status; continuing"
  else
    log "finished holdout_type=$doc_type model=$model"
  fi
}

require_tv_env 2>&1 | tee -a "$current_log"
log "pretrained holdout run root: $root_run_dir"

run_type "BENIN/DL"
run_type "EGYPT/DL"
run_type "GUINEA/DL"
run_type "MAURITIUS/ID"
run_type "MOZAMBIQUE/DL"

log "pretrained holdout queue complete"
