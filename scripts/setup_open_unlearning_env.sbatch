#!/usr/bin/env bash
#SBATCH --job-name=setup-open-unlearning
#SBATCH --partition=plgrid-gpu-a100
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=logs/setup-open-unlearning-%j.out
#SBATCH --error=logs/setup-open-unlearning-%j.err

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
cd "$REPO_ROOT"

if [[ -z "${SCRATCH:-}" ]]; then
  echo "ERROR: SCRATCH is not set." >&2
  exit 1
fi

MINIFORGE_DIR="${MINIFORGE_DIR:-$SCRATCH/miniforge3}"
ENV_DIR="${OPEN_UNLEARNING_ENV:-$SCRATCH/conda-envs/open-unlearning}"
PIP_CACHE_DIR="${PIP_CACHE_DIR:-$SCRATCH/.cache/pip}"
mkdir -p "$(dirname "$ENV_DIR")" "$PIP_CACHE_DIR" logs
export PIP_CACHE_DIR

if [[ ! -x "$MINIFORGE_DIR/bin/conda" ]]; then
  INSTALLER="$SCRATCH/Miniforge3-Linux-x86_64.sh"
  echo "Installing Miniforge under $MINIFORGE_DIR"
  curl -fL --retry 3 \
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
    -o "$INSTALLER"
  bash "$INSTALLER" -b -p "$MINIFORGE_DIR"
  rm -f "$INSTALLER"
fi

source "$MINIFORGE_DIR/etc/profile.d/conda.sh"

if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  echo "Creating Python 3.11 environment at $ENV_DIR"
  conda create -y -p "$ENV_DIR" python=3.11 pip
fi

cd "$REPO_ROOT/open-unlearning"
echo "Installing OpenUnlearning and lm-eval dependencies from README quickstart"
conda run -p "$ENV_DIR" python -m pip install '.[lm-eval]'

echo "Installing the prebuilt flash-attn wheel from the README alternative"
conda run -p "$ENV_DIR" python -m pip install \
  'https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.7.16/flash_attn-2.8.3+cu128torch2.9-cp311-cp311-linux_x86_64.whl'

echo "Checking OpenUnlearning imports and installed versions"
conda run -p "$ENV_DIR" python -c \
  'import accelerate, datasets, flash_attn, hydra, torch, transformers; print("hydra", hydra.__version__); print("torch", torch.__version__); print("transformers", transformers.__version__); print("flash_attn", flash_attn.__version__)'

echo "Environment ready: $ENV_DIR"
