#!/usr/bin/env bash
# Waits for any running train_torch_classifier.py to finish, then trains a
# full-data pretrained model (ImageNet norm + resized-image cache), generates
# a submission, and ensembles it with the holdout models' predictions.
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

timestamp="$(date +%Y%m%d_%H%M%S)"
run_dir="${RUN_DIR:-runs/full_pretrained_${timestamp}}"
mkdir -p "$run_dir"
current_log="$run_dir/current.log"

log() {
  printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$current_log"
}

model="${MODEL:-torchvision_efficientnet_b0}"
epochs="${EPOCHS:-8}"
cache_dir="${CACHE_DIR:-data/cache/png256}"

log "waiting for any running train_torch_classifier.py to finish"
while pgrep -f "train_torch_classifier.py train" >/dev/null 2>&1; do
  sleep 300
done
log "queue is free; starting full-data run: model=$model epochs=$epochs run_dir=$run_dir"

python scripts/train_torch_classifier.py train \
  --out-dir "$run_dir" \
  --epochs "$epochs" \
  --image-size "${IMAGE_SIZE:-224}" \
  --batch-size "${BATCH_SIZE:-8}" \
  --workers "${WORKERS:-4}" \
  --model "$model" \
  --pretrained \
  --normalize imagenet \
  --cache-dir "$cache_dir" \
  --lr "${LR:-0.0001}" \
  2>&1 | tee -a "$current_log"
status=${PIPESTATUS[0]}
if [[ "$status" -ne 0 ]]; then
  log "training failed status=$status; aborting"
  exit "$status"
fi

log "training done; generating submission from $run_dir/best.pt"
mkdir -p submissions
python scripts/train_torch_classifier.py predict \
  --checkpoint "$run_dir/best.pt" \
  --out "submissions/full_pretrained_${timestamp}.csv" \
  --cache-dir "$cache_dir" \
  2>&1 | tee -a "$current_log"

# Predict with each holdout model (they never saw one doc type each), then
# average everything into an ensemble submission.
holdout_root="${HOLDOUT_ROOT:-$(ls -1d runs/pretrained_holdout_* 2>/dev/null | sort | tail -1)}"
prediction_files=("$run_dir/public_test_predictions.csv")
if [[ -n "$holdout_root" && -d "$holdout_root" ]]; then
  log "using holdout models from $holdout_root"
  for ckpt in "$holdout_root"/*/best.pt; do
    [[ -f "$ckpt" ]] || continue
    ckpt_dir="$(dirname "$ckpt")"
    log "predicting with $ckpt"
    python scripts/train_torch_classifier.py predict \
      --checkpoint "$ckpt" \
      --out "$ckpt_dir/submission.csv" \
      --cache-dir "$cache_dir" \
      2>&1 | tee -a "$current_log"
    if [[ -f "$ckpt_dir/public_test_predictions.csv" ]]; then
      prediction_files+=("$ckpt_dir/public_test_predictions.csv")
    fi
  done
else
  log "no pretrained_holdout_* run found; skipping holdout predictions"
fi

if [[ "${#prediction_files[@]}" -gt 1 ]]; then
  log "ensembling ${#prediction_files[@]} prediction files"
  python scripts/ensemble_predictions.py "${prediction_files[@]}" \
    --out "submissions/ensemble_${timestamp}.csv" \
    2>&1 | tee -a "$current_log"
fi

log "overnight follow-up complete"
