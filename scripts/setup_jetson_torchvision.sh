#!/usr/bin/env bash
set -euo pipefail

VENV="${VENV:-.venv-tv}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
JETPACK_INDEX="${JETPACK_INDEX:-v61}"
TORCH_WHEEL="${TORCH_WHEEL:-torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl}"
TORCH_URL="${TORCH_URL:-https://developer.download.nvidia.com/compute/redist/jp/${JETPACK_INDEX}/pytorch/${TORCH_WHEEL}}"
TORCHVISION_REF="${TORCHVISION_REF:-v0.20.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.20.0}"
CUSPARSELT_NAME="${CUSPARSELT_NAME:-libcusparse_lt-linux-sbsa-0.5.2.1-archive}"
CUSPARSELT_URL="${CUSPARSELT_URL:-https://developer.download.nvidia.com/compute/cusparselt/redist/libcusparse_lt/linux-sbsa/${CUSPARSELT_NAME}.tar.xz}"
MAX_JOBS="${MAX_JOBS:-2}"

export PATH="$HOME/.local/bin:$PATH"

echo "Creating isolated TorchVision uv venv at: $VENV"
if [[ -x "$VENV/bin/python" ]]; then
  current_python="$("$VENV/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
else
  current_python=""
fi

if [[ "$current_python" == "$PYTHON_VERSION" ]]; then
  echo "Using existing $VENV with Python $current_python"
else
  if [[ -n "$current_python" ]]; then
    echo "Replacing $VENV Python $current_python with Python $PYTHON_VERSION"
    uv venv --clear --python "$PYTHON_VERSION" "$VENV"
  else
    uv venv --python "$PYTHON_VERSION" "$VENV"
  fi
fi

uv pip install --python "$VENV/bin/python" \
  "numpy>=1.26,<2.0" \
  "pillow>=10" \
  "scikit-learn>=1.7,<1.10" \
  "pip" \
  "setuptools<81" \
  "wheel" \
  "ninja"

UV_SKIP_WHEEL_FILENAME_CHECK=1 uv pip install \
  --python "$VENV/bin/python" \
  --no-cache-dir \
  "$TORCH_URL"

mkdir -p "$VENV/cusparselt"
if [[ ! -d "$VENV/cusparselt/$CUSPARSELT_NAME" ]]; then
  if [[ -f ".venv/cusparselt/$CUSPARSELT_NAME.tar.xz" ]]; then
    cp ".venv/cusparselt/$CUSPARSELT_NAME.tar.xz" "$VENV/cusparselt/"
  else
    curl -L --retry 3 -o "$VENV/cusparselt/$CUSPARSELT_NAME.tar.xz" "$CUSPARSELT_URL"
  fi
  tar -C "$VENV/cusparselt" -xf "$VENV/cusparselt/$CUSPARSELT_NAME.tar.xz"
fi

export LD_LIBRARY_PATH="$VENV/cusparselt/$CUSPARSELT_NAME/lib:${LD_LIBRARY_PATH:-}"

if ! "$VENV/bin/python" - <<PY >/dev/null 2>&1
import torchvision
raise SystemExit(0 if torchvision.__version__.startswith("$TORCHVISION_VERSION") else 1)
PY
then
  uv pip uninstall --python "$VENV/bin/python" torchvision >/dev/null 2>&1 || true
  BUILD_VERSION="$TORCHVISION_VERSION" MAX_JOBS="$MAX_JOBS" \
    "$VENV/bin/python" -m pip install --no-deps --no-build-isolation \
    "git+https://github.com/pytorch/vision.git@$TORCHVISION_REF"
fi

uv pip install --python "$VENV/bin/python" --no-deps \
  "timm>=1.0,<1.1" \
  "huggingface_hub" \
  "safetensors" \
  "pyyaml" \
  "packaging" \
  "tqdm" \
  "anyio" \
  "certifi" \
  "click" \
  "exceptiongroup" \
  "h11" \
  "httpcore" \
  "httpx" \
  "hf-xet" \
  "idna" \
  "typing-extensions"

activate_file="$VENV/bin/activate"
ld_line="export LD_LIBRARY_PATH=\"$VENV/cusparselt/$CUSPARSELT_NAME/lib:\${LD_LIBRARY_PATH:-}\""
if ! grep -F "$CUSPARSELT_NAME/lib" "$activate_file" >/dev/null; then
  printf '\n# FREUID experimental TorchVision runtime dependency.\n%s\n' "$ld_line" >> "$activate_file"
fi
if ! grep -F "UV_PROJECT_ENVIRONMENT=$VENV" "$activate_file" >/dev/null; then
  cat >>"$activate_file" <<EOF

# Keep this experimental TorchVision stack isolated from the project .venv.
export UV_PROJECT_ENVIRONMENT=$VENV
export UV_NO_SYNC=1
EOF
fi

"$VENV/bin/python" - <<'PY'
import torch
import torchvision
import timm

print("torch", torch.__version__)
print("torchvision", torchvision.__version__)
print("timm", timm.__version__)
print("cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("cuda_device", torch.cuda.get_device_name(0))

model = torchvision.models.efficientnet_b0(weights=None).eval()
x = torch.randn(1, 3, 224, 224)
if torch.cuda.is_available():
    model = model.cuda()
    x = x.cuda()
with torch.inference_mode():
    y = model(x)
print("efficientnet_b0_output_shape", tuple(y.shape), str(y.device))
PY

cat <<EOF

TorchVision environment ready.
Activate it with:
  source "$VENV/bin/activate"

This venv is intentionally separate from .venv. Use it for pretrained
TorchVision/timm experiments, not for the existing raw-PyTorch overnight path.
EOF
