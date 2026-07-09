# FREUID starter

Local starter for the Kaggle competition:
<https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai/data>

The archive is expected at:

```bash
the-freuid-challenge-2026-ijcai-ecai.zip
```

## What is in the data

The local archive contains:

- `train_labels.csv`: labeled training rows with `id`, `image_path`, `label`,
  `is_digital`, and `type`
- `train_sample_labels.csv`: 13 labeled sample rows
- `sample_submission.csv`: submission ids and placeholder labels
- image folders under `train/`, `train_sample/`, and `public_test/`

The labels are binary. The `type` column has five document groups in the current
archive, and `is_digital` separates digital from physical captures.

## Start here

Inspect the archive without unpacking the full 17.5 GB zip:

```bash
uv run python scripts/inspect_dataset.py --out data/summary/freuid.json
```

Extract only the small labeled sample set:

```bash
uv run python scripts/extract_sample.py --out data/sample
```

Create a trivial majority-class submission scaffold:

```bash
uv run python scripts/make_baseline_submission.py
```

Validate and submit a CSV to Kaggle:

```bash
./submit submissions/majority.csv -m "majority-class baseline"
```

The submit helper validates the header, row count, ids, and labels first. It is
a dry run by default; add `--yes` to upload:

```bash
./submit submissions/majority.csv -m "majority-class baseline" --yes
```

Render local demo assets from the labeled sample:

```bash
uv run python scripts/render_demo.py
```

The demo renderer writes:

- `demo/generated/freuid/hero-workflow.webm`
- `demo/generated/freuid/hero-workflow.mp4`
- `demo/generated/freuid/hero-workflow-poster.png`

The rendered sample is intentionally privacy-preserving: document imagery is
blurred and pixelated because the source appears to contain identity documents.

## Next modeling step

A practical first model is an image classifier that predicts `label` from the
training images while tracking validation metrics by `type` and `is_digital`.
Use stratified validation across `label`, `type`, and `is_digital` before
training larger models.

## Image-feature classifier

Train a CPU-safe first classifier on deterministic resized image features:

```bash
uv run python scripts/train_image_features.py \
  --out-dir runs/image_features \
  --image-size 32
```

For a quick smoke test:

```bash
uv run python scripts/train_image_features.py \
  --out-dir runs/smoke \
  --limit 128 \
  --image-size 16 \
  --max-iter 200
```

Generate a full Kaggle submission from the saved model:

```bash
uv run python scripts/predict_image_features.py \
  --model runs/image_features/model.pkl \
  --out submissions/image_features.csv
```

The prediction script scores available `public_test` images and fills the
currently unavailable private rows from `sample_submission.csv` with dummy
labels. Validate before upload:

```bash
./submit submissions/image_features.csv -m "image-feature classifier"
```

## Jetson access

Use the Tailscale-connected Jetson for remote runs without storing passwords in
the repo:

```bash
scripts/jetson_connect.sh print-key
```

Add that public key to the Jetson user's `~/.ssh/authorized_keys` once, then
verify access:

```bash
scripts/jetson_connect.sh test
```

By default the helper connects to `luke@100.69.93.80`. Override with
`JETSON_USER`, `JETSON_HOST`, `JETSON_KEY`, or `JETSON_REMOTE_DIR` if the board
uses a different login. To sync only repo code, excluding datasets and generated
outputs:

```bash
scripts/jetson_connect.sh sync-code
```

The project supports Python 3.10+ so the Jetson can use one repo-local `uv`
environment for both normal scripts and NVIDIA GPU PyTorch. Set it up on the
Jetson with:

```bash
scripts/jetson_connect.sh sync-code
scripts/jetson_connect.sh run 'cd /home/luke/FREUID && bash scripts/setup_jetson_gpu.sh'
```

Then run GPU work from the same repo folder:

```bash
cd /home/luke/FREUID
source .venv/bin/activate
python scripts/<gpu-script>.py
```

After activation, `uv run` is also safe because the Jetson setup exports
`UV_NO_SYNC=1`. This matters because NVIDIA's Jetson PyTorch wheel is installed
outside the normal lockfile; a plain syncing `uv run` can otherwise remove it.
Use explicit `uv sync` only when you mean to refresh project dependencies, then
rerun `bash scripts/setup_jetson_gpu.sh` to restore CUDA Torch.

The helper defaults to Python 3.10 and NVIDIA's JetPack 6.1 PyTorch wheel index.
If the board image needs a different wheel, override `JETPACK_INDEX` and
`TORCH_WHEEL` when running the script.

Do not install PyPI `torchvision` or `timm` into this env for now. The available
aarch64 torchvision wheel is not compatible with NVIDIA's Jetson PyTorch wheel
on this board and can replace or break CUDA-enabled Torch.

## Jetson overnight Torch run

The Jetson workflow uses raw PyTorch only, avoiding `torchvision` and `timm`.
The default overnight model is an EfficientNet/MobileNet-style document
classifier with depthwise blocks, squeeze-excitation, aspect-ratio-preserving
image padding, mild document-safe augmentation, label smoothing, and AMP.
After syncing code and activating the Jetson `.venv`, start the controlled
overnight queue:

```bash
cd /home/luke/FREUID
source .venv/bin/activate
bash scripts/run_overnight_jetson.sh
```

The runner writes `runs/overnight_<timestamp>/`, logs system info, runs smoke,
small, medium, and full configs sequentially, retries CUDA/RAM OOM runs at
batch size 4, and writes candidate CSVs under `submissions/`.

Monitor progress with:

```bash
tail -f runs/overnight_*/current.log
htop
tegrastats
```

Pull Jetson artifacts back to another machine with:

```bash
scripts/jetson_connect.sh sync-results
```

For leaderboard-like validation, use document-type holdouts and the official
FREUID metric instead of random F1:

```bash
cd /home/luke/FREUID
source .venv/bin/activate
bash scripts/run_holdout_types_jetson.sh
```

## Experimental Jetson TorchVision stack

The main `.venv` intentionally avoids `torchvision` to keep NVIDIA CUDA Torch
stable. For pretrained-model experiments, build a separate environment:

```bash
cd /home/luke/FREUID
bash scripts/setup_jetson_torchvision.sh
source .venv-tv/bin/activate
```

This installs NVIDIA's Jetson CUDA Torch wheel and builds torchvision from
source against it, then installs `timm` for model experiments. It does not
modify the working `.venv`.

Run pretrained document-type holdout experiments with:

```bash
source .venv-tv/bin/activate
EPOCHS=4 MODEL=torchvision_efficientnet_b0 bash scripts/run_pretrained_holdout_jetson.sh
```

Other supported pretrained model names in `scripts/train_torch_classifier.py`
include `torchvision_convnext_tiny` and `timm_tf_efficientnet_b0`.

## Full-data follow-up run and ensembling

`scripts/train_torch_classifier.py` supports `--normalize imagenet` (use with
pretrained weights) and `--cache-dir <dir>` (lazily builds a lossless PNG cache
of images resized to `--cache-size`, default 256px, which removes most of the
per-epoch JPEG decode cost).

Queue a full-data pretrained run that starts automatically once the current
training process exits, then writes a submission and an ensemble with the
latest `pretrained_holdout_*` models:

```bash
source .venv-tv/bin/activate
nohup bash scripts/run_full_after_holdout_jetson.sh > /dev/null 2>&1 &
```

Knobs via env vars: `EPOCHS` (default 8), `MODEL`, `BATCH_SIZE`, `LR`,
`CACHE_DIR`, `HOLDOUT_ROOT`. Average arbitrary prediction files with:

```bash
python scripts/ensemble_predictions.py runs/*/public_test_predictions.csv \
  --out submissions/ensemble.csv
```
