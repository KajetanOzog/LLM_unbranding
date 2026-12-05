#!/usr/bin/env bash
#SBATCH --job-name=unlearn-grid
#SBATCH --partition=plgrid-gpu-gh200
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --output=logs/unlearn-grid-%A_%a.out
#SBATCH --error=logs/unlearn-grid-%A_%a.err

set -euo pipefail

# ==================================================
# PATHS
# ==================================================

REPO_ROOT="${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is not set}"
TRAIN_SCRIPT="$REPO_ROOT/scripts/unlearn_open_unlearning.sbatch"

if [[ -z "${GRID_MANIFEST:-}" || ! -f "$GRID_MANIFEST" ]]; then
    echo "ERROR: Grid manifest not found: ${GRID_MANIFEST:-unset}" >&2
    exit 1
fi

if [[ ! -f "$TRAIN_SCRIPT" ]]; then
    echo "ERROR: Training script not found: $TRAIN_SCRIPT" >&2
    exit 1
fi

# ==================================================
# READ EXPERIMENT PARAMETERS
# ==================================================

TASK_INDEX="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is not set}"

LINE="$(sed -n "$((TASK_INDEX + 1))p" "$GRID_MANIFEST")"

if [[ -z "$LINE" ]]; then
    echo "ERROR: No manifest entry for task $TASK_INDEX" >&2
    exit 1
fi

IFS=$'\t' read -r \
    MODEL_NAME \
    METHOD \
    BRAND \
    LR \
    EPOCHS <<< "$LINE"

if [[ -z "$MODEL_NAME" || -z "$METHOD" || -z "$BRAND" || -z "$LR" || -z "$EPOCHS" ]]; then
    echo "ERROR: Invalid manifest entry:" >&2
    echo "$LINE" >&2
    exit 1
fi

# ==================================================
# RUN EXPERIMENT
# ==================================================

echo "========================================"
echo "Open-Unlearning array task"
echo "========================================"
echo "Job ID:    $SLURM_JOB_ID"
echo "Array ID:  $SLURM_ARRAY_JOB_ID"
echo "Task:      $TASK_INDEX"
echo "Model:     $MODEL_NAME"
echo "Method:    $METHOD"
echo "Brand:     $BRAND"
echo "LR:        $LR"
echo "Epochs:    $EPOCHS"
echo "Manifest:  $GRID_MANIFEST"
echo "========================================"

cd "$REPO_ROOT"

bash "$TRAIN_SCRIPT" \
    "$MODEL_NAME" \
    "$METHOD" \
    "$BRAND" \
    "$LR" \
    "$EPOCHS"

echo "Task $TASK_INDEX completed successfully."
