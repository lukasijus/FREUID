#!/usr/bin/env bash
set -euo pipefail

VENV="${VENV:-.venv}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
JETPACK_INDEX="${JETPACK_INDEX:-v61}"
TORCH_WHEEL="${TORCH_WHEEL:-torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl}"
TORCH_URL="${TORCH_URL:-https://developer.download.nvidia.com/compute/redist/jp/${JETPACK_INDEX}/pytorch/${TORCH_WHEEL}}"
CUSPARSELT_NAME="${CUSPARSELT_NAME:-libcusparse_lt-linux-sbsa-0.5.2.1-archive}"
CUSPARSELT_URL="${CUSPARSELT_URL:-https://developer.download.nvidia.com/compute/cusparselt/redist/libcusparse_lt/linux-sbsa/${CUSPARSELT_NAME}.tar.xz}"

export PATH="$HOME/.local/bin:$PATH"

echo "Creating GPU uv venv at: $VENV"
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
# shellcheck source=/dev/null
source "$VENV/bin/activate"

uv sync --python "$PYTHON_VERSION"
UV_SKIP_WHEEL_FILENAME_CHECK=1 uv pip install \
  --python "$VENV/bin/python" \
  --no-cache-dir \
  "$TORCH_URL"
uv pip uninstall --python "$VENV/bin/python" torchvision timm >/dev/null 2>&1 || true

mkdir -p "$VENV/cusparselt"
if [[ ! -d "$VENV/cusparselt/$CUSPARSELT_NAME" ]]; then
  curl -L --retry 3 -o "$VENV/cusparselt/$CUSPARSELT_NAME.tar.xz" "$CUSPARSELT_URL"
  tar -C "$VENV/cusparselt" -xf "$VENV/cusparselt/$CUSPARSELT_NAME.tar.xz"
fi

export LD_LIBRARY_PATH="$VENV/cusparselt/$CUSPARSELT_NAME/lib:${LD_LIBRARY_PATH:-}"
activate_file="$VENV/bin/activate"
ld_line="export LD_LIBRARY_PATH=\"$VENV/cusparselt/$CUSPARSELT_NAME/lib:\\${LD_LIBRARY_PATH:-}\""
if ! grep -F "$CUSPARSELT_NAME/lib" "$activate_file" >/dev/null; then
  printf '\n# FREUID Jetson PyTorch runtime dependency.\n%s\n' "$ld_line" >> "$activate_file"
fi
if ! grep -F "UV_NO_SYNC=1" "$activate_file" >/dev/null; then
  cat >>"$activate_file" <<'EOF'

# Keep uv run from removing NVIDIA's out-of-band Jetson PyTorch wheel.
export UV_NO_SYNC=1
EOF
fi

python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("cuda_device", torch.cuda.get_device_name(0))
PY

cat <<EOF

GPU environment ready.
Activate it with:
  source "$VENV/bin/activate"

This is the repo .venv on Jetson, managed by uv with Python $PYTHON_VERSION plus
NVIDIA's Jetson PyTorch wheel. It intentionally excludes PyPI torchvision/timm:
the available aarch64 torchvision wheel replaces or breaks NVIDIA CUDA Torch on
this board.

Override the wheel if this JetPack image needs a different one:
  JETPACK_INDEX=v60 TORCH_WHEEL=<wheel-name> scripts/setup_jetson_gpu.sh
EOF
