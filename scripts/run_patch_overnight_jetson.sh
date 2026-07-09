#!/usr/bin/env bash
# Waits for any running train_torch_classifier.py to finish, then:
#   1. trains a MOZAMBIQUE/DL holdout model on native-resolution patches
#      (generalization evidence at this patch size)
#   2. trains a full-data patch model and generates a submission
#   3. ensembles with any earlier prediction files that exist
# Retries with a smaller batch size if training exits with the OOM code (88).
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

timestamp="$(date +%Y%m%d_%H%M%S)"
root_dir="${RUN_ROOT:-runs/patch_overnight_${timestamp}}"
mkdir -p "$root_dir"
current_log="$root_dir/current.log"

log() {
  printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$current_log"
}

model="${MODEL:-torchvision_efficientnet_b0}"
patch_size="${PATCH_SIZE:-320}"

train_with_oom_retry() {
  local out_dir="$1"; shift
  local batch_size="${BATCH_SIZE:-8}"
  while true; do
    log "training out_dir=$out_dir batch_size=$batch_size patch_size=$patch_size $*"
    python scripts/train_torch_classifier.py train \
      --out-dir "$out_dir" \
      --image-size "$patch_size" \
      --batch-size "$batch_size" \
      --workers "${WORKERS:-4}" \
      --model "$model" \
      --pretrained \
      --normalize imagenet \
      --view patch \
      --lr "${LR:-0.0001}" \
      "$@" \
      2>&1 | tee -a "$current_log"
    local status=${PIPESTATUS[0]}
    if [[ "$status" -eq 88 && "$batch_size" -gt 2 ]]; then
      batch_size=$((batch_size / 2))
      log "OOM detected; retrying with batch_size=$batch_size"
      continue
    fi
    return "$status"
  done
}

log "waiting for any running train_torch_classifier.py to finish"
while pgrep -f "train_torch_classifier.py train" >/dev/null 2>&1; do
  sleep 300
done
log "queue is free; patch overnight run root: $root_dir (model=$model patch_size=$patch_size)"

holdout_dir="$root_dir/MOZAMBIQUE_DL_patch${patch_size}"
if ! train_with_oom_retry "$holdout_dir" \
    --holdout-type "MOZAMBIQUE/DL" --epochs "${HOLDOUT_EPOCHS:-4}"; then
  log "holdout training failed; continuing to full-data run anyway"
fi

full_dir="$root_dir/full_patch${patch_size}"
if ! train_with_oom_retry "$full_dir" --epochs "${EPOCHS:-6}"; then
  log "full-data training failed; aborting"
  exit 1
fi

log "generating submission from $full_dir/best.pt"
mkdir -p submissions
python scripts/train_torch_classifier.py predict \
  --checkpoint "$full_dir/best.pt" \
  --out "submissions/patch${patch_size}_full_${timestamp}.csv" \
  --batch-size 16 \
  2>&1 | tee -a "$current_log"

python scripts/train_torch_classifier.py predict \
  --checkpoint "$holdout_dir/best.pt" \
  --out "$holdout_dir/submission.csv" \
  --batch-size 16 \
  2>&1 | tee -a "$current_log"

# Ensemble the patch models with the strongest earlier prediction sets.
prediction_files=()
for candidate in \
  "$full_dir/public_test_predictions.csv" \
  "$holdout_dir/public_test_predictions.csv" \
  "runs/full_pretrained_20260708_214221/public_test_predictions.csv"; do
  [[ -f "$candidate" ]] && prediction_files+=("$candidate")
done
if [[ "${#prediction_files[@]}" -gt 1 ]]; then
  log "ensembling ${#prediction_files[@]} prediction files"
  python scripts/ensemble_predictions.py "${prediction_files[@]}" \
    --out "submissions/patch${patch_size}_ensemble_${timestamp}.csv" \
    2>&1 | tee -a "$current_log"
fi

log "patch overnight run complete"
