#!/usr/bin/env bash
#SBATCH --job-name=unlearn
#SBATCH --partition=plgrid-gpu-a100
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --output=logs/unlearn-%j.out
#SBATCH --error=logs/unlearn-%j.err

set -euo pipefail

# Usage:
#   sbatch scripts/unlearn_open_unlearning.sbatch MODEL METHOD BRAND [LR] [EPOCHS]
# Example:
#   sbatch scripts/unlearn_open_unlearning.sbatch Qwen3-8B NPO Audi 1e-5 1

# User inputs and fixed training settings
MODEL_NAME="${1:-}"
METHOD="${2:-}"
BRAND_INPUT="${3:-}"
LR="${4:-1e-5}"
EPOCHS="${5:-1}"
BATCH_SIZE=1
GRAD_ACCUM=8

# Paths and input validation
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
cd "$REPO_ROOT"

if (( $# < 3 || $# > 5 )) || [[ -z "$MODEL_NAME" || -z "$METHOD" || -z "$BRAND_INPUT" ]]; then
  echo "ERROR: Provide MODEL METHOD BRAND [LR] [EPOCHS]. See usage comments at the top of this script." >&2
  exit 2
fi
if [[ -z "${SCRATCH:-}" ]]; then
  echo "ERROR: SCRATCH is not set." >&2
  exit 1
fi

ENV_DIR="${OPEN_UNLEARNING_ENV:-$SCRATCH/conda-envs/open-unlearning}"
MODEL_CONFIG="$REPO_ROOT/open-unlearning/configs/model/$MODEL_NAME.yaml"
METHOD_CONFIG="$REPO_ROOT/open-unlearning/configs/trainer/$METHOD.yaml"

if [[ ! -f "$MODEL_CONFIG" ]]; then
  echo "ERROR: Unknown model '$MODEL_NAME'; no config at $MODEL_CONFIG." >&2
  exit 1
fi
if [[ ! -f "$METHOD_CONFIG" ]]; then
  echo "ERROR: Unknown method '$METHOD'; no config at $METHOD_CONFIG." >&2
  exit 1
fi
if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  echo "ERROR: OpenUnlearning environment not found at $ENV_DIR." >&2
  echo "Set it up first with: sbatch scripts/setup_open_unlearning_env.sbatch" >&2
  exit 1
fi

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "ERROR: This is a Slurm batch script; submit it with sbatch." >&2
  exit 1
fi

MODEL_ID="$("$ENV_DIR/bin/python" - "$MODEL_CONFIG" <<'PY'
import sys
import yaml

with open(sys.argv[1], encoding="utf-8") as f:
    config = yaml.safe_load(f)
print(config["model_args"]["pretrained_model_name_or_path"])
PY
)"
MODEL_PATH="${MODEL_PATH:-$SCRATCH/models/${MODEL_ID//\//__}}"
if [[ ! -d "$MODEL_PATH" ]] || [[ -z "$(ls -A "$MODEL_PATH" 2>/dev/null)" ]]; then
  echo "ERROR: Model weights not found at $MODEL_PATH." >&2
  echo "Download $MODEL_ID first with scripts/download_model.sbatch." >&2
  exit 1
fi

normalize_brand() {
  local value="${1,,}"
  value="${value//[^a-z0-9]/}"
  printf '%s' "$value"
}

BRAND_NORMALIZED="$(normalize_brand "$BRAND_INPUT")"
BRAND_FILE=""
for candidate in "$REPO_ROOT"/dataset/train/forget/*/forget_*.jsonl; do
  filename="${candidate##*/}"
  slug="${filename#forget_}"
  slug="${slug%.jsonl}"
  if [[ "$(normalize_brand "$slug")" == "$BRAND_NORMALIZED" ]]; then
    BRAND_FILE="$candidate"
    BRAND_SLUG="$slug"
    CATEGORY="$(basename "$(dirname "$candidate")")"
    break
  fi
done
if [[ -z "$BRAND_FILE" ]]; then
  echo "ERROR: No forget training file found for brand '$BRAND_INPUT'." >&2
  echo "Available files are under dataset/train/forget/<category>/forget_<brand>.jsonl." >&2
  exit 1
fi

RETAIN_FILE="$REPO_ROOT/dataset/train/retain/all_combined_retain.jsonl"
if [[ ! -f "$RETAIN_FILE" ]]; then
  echo "ERROR: Retain dataset not found at $RETAIN_FILE." >&2
  exit 1
fi

METHOD_SLUG="${METHOD,,}"
TASK_NAME="${TASK_NAME:-${METHOD_SLUG}_${BRAND_SLUG}_lr${LR}_ep${EPOCHS}}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/saves/$MODEL_NAME/$TASK_NAME}"

# Environment setup and launch
module load CUDA/12.8.0
export PATH="$ENV_DIR/bin:$PATH"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SCRATCH/.cache/torch_extensions/open-unlearning-${SLURM_JOB_ID}}"
export MAX_JOBS="${MAX_JOBS:-4}"
export HF_HOME="${HF_HOME:-$SCRATCH/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$SCRATCH/.cache/triton}"
mkdir -p "$TORCH_EXTENSIONS_DIR" "$HF_HOME" "$HF_HUB_CACHE" "$TRITON_CACHE_DIR" "$OUTPUT_DIR" logs

# Prebuild once so distributed ranks do not race to compile CPUAdam.
"$ENV_DIR/bin/python" - <<'PY'
import torch
from deepspeed.ops.adam import DeepSpeedCPUAdam

optimizer = DeepSpeedCPUAdam([torch.nn.Parameter(torch.zeros(1))])
del optimizer
PY

MASTER_PORT=$((10000 + SLURM_JOB_ID % 50000))
cd "$REPO_ROOT/open-unlearning"

echo "Model: $MODEL_NAME ($MODEL_ID)"
echo "Method: $METHOD"
echo "Brand: $BRAND_INPUT ($CATEGORY/$BRAND_SLUG)"
echo "Forget data: $BRAND_FILE"
echo "Retain data: $RETAIN_FILE"
echo "Output: $OUTPUT_DIR"

"$ENV_DIR/bin/accelerate" launch \
  --config_file configs/accelerate/unbranding_a100.yaml \
  --main_process_port "$MASTER_PORT" \
  src/train.py \
  --config-name=unlearn.yaml \
  experiment=unlearn/unbranding \
  "brand=$BRAND_INPUT" \
  "brand_slug=$BRAND_SLUG" \
  "category=$CATEGORY" \
  "trainer=$METHOD" \
  "model=$MODEL_NAME" \
  "model.model_args.pretrained_model_name_or_path=$MODEL_PATH" \
  "model.tokenizer_args.pretrained_model_name_or_path=$MODEL_PATH" \
  "trainer.args.learning_rate=$LR" \
  "trainer.args.num_train_epochs=$EPOCHS" \
  trainer.args.seed=0 \
  trainer.args.do_eval=false \
  trainer.args.eval_on_start=false \
  trainer.args.eval_strategy=no \
  "trainer.args.per_device_train_batch_size=$BATCH_SIZE" \
  "trainer.args.gradient_accumulation_steps=$GRAD_ACCUM" \
  trainer.args.gradient_checkpointing=true \
  "data.forget.Unbranding_forget.args.hf_args.data_files=$BRAND_FILE" \
  "data.retain.Unbranding_retain.args.hf_args.data_files=$RETAIN_FILE" \
  "paths.root_dir=$REPO_ROOT" \
  "paths.output_dir=$OUTPUT_DIR" \
  "task_name=$TASK_NAME"

echo "Training completed. Starting validation generation."

VALIDATION_MODEL_CONFIG="${VALIDATION_MODEL_CONFIG:-qwen3-8b-base}"

VALIDATION_OUTPUT="$REPO_ROOT/results/open_unlearning/validation"

scripts/container.sh eval/generate_validation.py \
    --model-path "$OUTPUT_DIR" \
    --model-config "$VALIDATION_MODEL_CONFIG" \
    --model-name "$MODEL_NAME" \
    --model-label "$TASK_NAME" \
    --brand "$BRAND_SLUG" \
    --val-dir "$REPO_ROOT/dataset/val" \
    --out "$VALIDATION_OUTPUT" \
    --batch-size 32

echo "Validation generation completed successfully."

echo "Removing training checkpoint..."

case "$OUTPUT_DIR" in
    "$REPO_ROOT"/saves/*)
        rm -rf -- "$OUTPUT_DIR"
        ;;
    *)
        echo "ERROR: Refusing to delete unexpected path: $OUTPUT_DIR" >&2
        exit 1
        ;;
esac

echo "Checkpoint removed."