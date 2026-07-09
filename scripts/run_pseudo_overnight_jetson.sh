#!/usr/bin/env bash
# Pseudo-attack (tool-invariant inconsistency detection) overnight queue:
#   1. MOZAMBIQUE/DL holdout with pseudo-attacks  (hard-type generalization)
#   2. EGYPT/DL holdout with pseudo-attacks       (second hard type)
#   3. full-data model with pseudo-attacks -> submission + ensemble
# All global 224px view with the PNG cache for fast epochs.
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

timestamp="$(date +%Y%m%d_%H%M%S)"
root_dir="${RUN_ROOT:-runs/pseudo_overnight_${timestamp}}"
mkdir -p "$root_dir"
current_log="$root_dir/current.log"

log() {
  printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$current_log"
}

model="${MODEL:-torchvision_efficientnet_b0}"
cache_dir="${CACHE_DIR:-data/cache/png256}"

train_one() {
  local out_dir="$1"; shift
  log "training out_dir=$out_dir $*"
  python scripts/train_torch_classifier.py train \
    --out-dir "$out_dir" \
    --image-size "${IMAGE_SIZE:-224}" \
    --batch-size "${BATCH_SIZE:-8}" \
    --workers "${WORKERS:-4}" \
    --model "$model" \
    --pretrained \
    --normalize imagenet \
    --cache-dir "$cache_dir" \
    --pseudo-attacks \
    --pseudo-prob "${PSEUDO_PROB:-0.3}" \
    --lr "${LR:-0.0001}" \
    "$@" \
    2>&1 | tee -a "$current_log"
  return "${PIPESTATUS[0]}"
}

log "waiting for any running train_torch_classifier.py to finish"
while pgrep -f "train_torch_classifier.py train" >/dev/null 2>&1; do
  sleep 300
done
log "queue is free; pseudo overnight run root: $root_dir (model=$model)"

train_one "$root_dir/MOZAMBIQUE_DL_pseudo" \
  --holdout-type "MOZAMBIQUE/DL" --epochs "${HOLDOUT_EPOCHS:-5}" \
  || log "MOZAMBIQUE holdout failed; continuing"

train_one "$root_dir/EGYPT_DL_pseudo" \
  --holdout-type "EGYPT/DL" --epochs "${HOLDOUT_EPOCHS:-5}" \
  || log "EGYPT holdout failed; continuing"

if ! train_one "$root_dir/full_pseudo" --epochs "${EPOCHS:-8}"; then
  log "full-data training failed; aborting"
  exit 1
fi

log "generating submission from $root_dir/full_pseudo/best.pt"
mkdir -p submissions
python scripts/train_torch_classifier.py predict \
  --checkpoint "$root_dir/full_pseudo/best.pt" \
  --out "submissions/pseudo_full_${timestamp}.csv" \
  --cache-dir "$cache_dir" \
  --batch-size 16 \
  2>&1 | tee -a "$current_log"

prediction_files=("$root_dir/full_pseudo/public_test_predictions.csv")
for ckpt_dir in "$root_dir/MOZAMBIQUE_DL_pseudo" "$root_dir/EGYPT_DL_pseudo"; do
  if [[ -f "$ckpt_dir/best.pt" ]]; then
    python scripts/train_torch_classifier.py predict \
      --checkpoint "$ckpt_dir/best.pt" \
      --out "$ckpt_dir/submission.csv" \
      --cache-dir "$cache_dir" \
      --batch-size 16 \
      2>&1 | tee -a "$current_log"
    [[ -f "$ckpt_dir/public_test_predictions.csv" ]] \
      && prediction_files+=("$ckpt_dir/public_test_predictions.csv")
  fi
done

if [[ "${#prediction_files[@]}" -gt 1 ]]; then
  log "ensembling ${#prediction_files[@]} pseudo-attack models"
  python scripts/ensemble_predictions.py "${prediction_files[@]}" \
    --out "submissions/pseudo_ensemble_${timestamp}.csv" \
    2>&1 | tee -a "$current_log"
fi

log "pseudo overnight run complete"
