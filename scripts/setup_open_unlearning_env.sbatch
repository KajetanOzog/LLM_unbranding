#!/usr/bin/env bash
#SBATCH --job-name=setup-open-unlearning
#SBATCH --partition=plgrid-gpu-gh200
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/setup-open-unlearning-%j.out
#SBATCH --error=logs/setup-open-unlearning-%j.err

set -euo pipefail

echo "========================================"
echo "Open-Unlearning environment setup"
echo "Hostname: $(hostname)"
echo "Architecture: $(uname -m)"
echo "Kernel: $(uname -r)"
echo "========================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
cd "$REPO_ROOT"

if [[ -z "${SCRATCH:-}" ]]; then
    echo "ERROR: SCRATCH is not set." >&2
    exit 1
fi

# --------------------------------------------------
# 1. Detect architecture
# --------------------------------------------------

ARCH="$(uname -m)"

case "$ARCH" in
    x86_64)
        MINIFORGE_ARCH="x86_64"
        FLASH_ATTN_MODE="${FLASH_ATTN_MODE:-wheel}"
        ;;
    aarch64)
        MINIFORGE_ARCH="aarch64"
        FLASH_ATTN_MODE="${FLASH_ATTN_MODE:-skip}"
        ;;
    *)
        echo "ERROR: Unsupported architecture: $ARCH" >&2
        exit 1
        ;;
esac

echo "Detected architecture: $MINIFORGE_ARCH"
echo "FlashAttention mode: $FLASH_ATTN_MODE"

# --------------------------------------------------
# 2. Paths
# --------------------------------------------------

MINIFORGE_DIR="${MINIFORGE_DIR:-$SCRATCH/miniforge3-$MINIFORGE_ARCH}"
ENV_DIR="${OPEN_UNLEARNING_ENV:-$SCRATCH/conda-envs/open-unlearning-$MINIFORGE_ARCH}"
PIP_CACHE_DIR="${PIP_CACHE_DIR:-$SCRATCH/.cache/pip}"
mkdir -p "$(dirname "$ENV_DIR")" "$PIP_CACHE_DIR" logs
export PIP_CACHE_DIR

# --------------------------------------------------
# 3. Install Miniforge
# --------------------------------------------------

if [[ ! -x "$MINIFORGE_DIR/bin/conda" ]]; then
    INSTALLER="$SCRATCH/Miniforge3-Linux-${MINIFORGE_ARCH}.sh"
    echo "Installing Miniforge under $MINIFORGE_DIR"
    curl -fL --retry 3 \
        "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-${MINIFORGE_ARCH}.sh" \
        -o "$INSTALLER"
    bash "$INSTALLER" -b -p "$MINIFORGE_DIR"
    rm -f "$INSTALLER"
else
    echo "Miniforge already installed: $MINIFORGE_DIR"
fi

source "$MINIFORGE_DIR/etc/profile.d/conda.sh"

# --------------------------------------------------
# 4. Create Conda environment
# --------------------------------------------------

if [[ ! -x "$ENV_DIR/bin/python" ]]; then
    echo "Creating Python 3.11 environment at $ENV_DIR"
    conda create -y -p "$ENV_DIR" python=3.11 pip
else
    echo "Conda environment already exists: $ENV_DIR"
fi

# Install the CUDA-enabled PyTorch build before project dependencies. The
# default PyPI wheel on this aarch64 setup is CPU-only (torch+cpu).
echo "Installing PyTorch 2.9.1 with CUDA 12.8 support"
conda run -p "$ENV_DIR" python -m pip install \
    --force-reinstall \
    --index-url https://download.pytorch.org/whl/cu128 \
    'torch==2.9.1'

# --------------------------------------------------
# 5. Install Open-Unlearning dependencies
# --------------------------------------------------

cd "$REPO_ROOT/open-unlearning"
echo "Installing OpenUnlearning and lm-eval dependencies"
conda run -p "$ENV_DIR" python -m pip install '.[lm-eval]'

# --------------------------------------------------
# 6. Install FlashAttention
# --------------------------------------------------

case "$FLASH_ATTN_MODE" in

    wheel)
        if [[ "$ARCH" != "x86_64" ]]; then
            echo "ERROR: Prebuilt wheel is only available for x86_64."
            exit 1
        fi

        echo "Installing prebuilt FlashAttention wheel"
        conda run -p "$ENV_DIR" python -m pip install \
            'https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.7.16/flash_attn-2.8.3+cu128torch2.9-cp311-cp311-linux_x86_64.whl'
        ;;

    source)
        echo "Building FlashAttention from source"

        if ! command -v nvcc >/dev/null 2>&1; then
            echo "ERROR: nvcc not found. CUDA toolkit is required."
            exit 1
        fi

        export MAX_JOBS="${MAX_JOBS:-4}"

        conda run -p "$ENV_DIR" python -m pip install \
            flash-attn==2.8.3 \
            --no-build-isolation
        ;;

    skip)
        echo "Skipping FlashAttention installation."
        ;;

    *)
        echo "ERROR: Unknown FLASH_ATTN_MODE: $FLASH_ATTN_MODE"
        echo "Available modes: wheel, source, skip"
        exit 1
        ;;
esac

# --------------------------------------------------
# 7. Verify installation
# --------------------------------------------------

echo "Checking installed packages"

conda run -p "$ENV_DIR" python - <<'PY'
import platform
import torch
import accelerate
import datasets
import hydra
import transformers

print("Architecture:", platform.machine())
print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.version.cuda is None:
    raise SystemExit("ERROR: CPU-only PyTorch installed; expected a CUDA-enabled build.")
print("Transformers:", transformers.__version__)
print("Accelerate:", accelerate.__version__)
print("Datasets:", datasets.__version__)
print("Hydra:", hydra.__version__)

try:
    import flash_attn
    print("FlashAttention:", flash_attn.__version__)
except ImportError:
    print("FlashAttention: not installed")

print("Core imports: OK")
PY

echo "========================================"
echo "Environment ready!"
echo "Architecture: $ARCH"
echo "Environment: $ENV_DIR"
echo "========================================"
