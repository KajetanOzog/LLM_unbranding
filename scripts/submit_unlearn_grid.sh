
#!/usr/bin/env bash

set -euo pipefail

# ==================================================
# EXPERIMENT CONFIGURATION
# Edit these values before submitting the grid.
# ==================================================

# Model config name (without .yaml), copied from open-unlearning/configs/model/:
# MODEL_NAME="Llama-3.1-8B-Instruct"
# MODEL_NAME="Qwen3-8B"
# MODEL_NAME="Qwen3-14B"
# MODEL_NAME="Qwen3-32B"
# MODEL_NAME="Mistral-7B-Instruct-v0.3"
# MODEL_NAME="Gemma-4-12B-it"
MODEL_NAME="Phi-4"

# Trainer config name (without .yaml), copied from open-unlearning/configs/trainer/:
METHOD="SimNPO"
# METHOD="NPO"   
# METHOD="GradAscent"
# METHOD="GradDiff"

# Brands: comment out any brand you do not want to run.
BRANDS=(
    Audi
    # BMW
    # Porsche
    # Tesla

    # Adidas
    # "New Balance"
    # Nike
    # Puma

    # "Domino's"
    # KFC
    # "McDonald's"
    # Subway

    # "Coca-Cola"
    # Monster
    # Pepsi
    # "Red Bull"

    # Samsung
    # Apple
    # Google
    # Microsoft
)

# Learning rates
LEARNING_RATES=(
    1e-6
    # 5e-6
    # 1e-5
    # 5e-5
    # 1e-4
)

# Number of training epochs
EPOCHS_LIST=(
    1
    # 2
    # 3
    # 4
    # 5
    # 6
    # 7
    # 8
)

# Phi-4 measurements: peak RAM was about 305 GiB; 350G leaves roughly 15% headroom.
CPUS_PER_TASK=8
MEMORY_PER_TASK=200G
if [[ "$MODEL_NAME" == "Phi-4" ]]; then
    MEMORY_PER_TASK=350G
fi

# Set to true to generate the manifest without submitting jobs.
DRY_RUN=false

# ==================================================
# PATHS
# ==================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

ARRAY_SCRIPT="$REPO_ROOT/scripts/run_unlearning_array.sbatch"

cd "$REPO_ROOT"

if [[ ! -f "$REPO_ROOT/scripts/unlearn_open_unlearning.sbatch" ]]; then
    echo "ERROR: Training script not found."
    exit 1
fi

if [[ ! -f "$ARRAY_SCRIPT" ]]; then
    echo "ERROR: Array wrapper not found: $ARRAY_SCRIPT"
    exit 1
fi

# ==================================================
# GENERATE JOB MANIFEST
# ==================================================

MANIFEST_DIR="$REPO_ROOT/results/open_unlearning/job_manifests"
mkdir -p "$MANIFEST_DIR" "$REPO_ROOT/logs"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
MANIFEST="$MANIFEST_DIR/grid_${TIMESTAMP}.tsv"

: > "$MANIFEST"

TASK_COUNT=0

for BRAND in "${BRANDS[@]}"; do
    for LR in "${LEARNING_RATES[@]}"; do
        for EPOCHS in "${EPOCHS_LIST[@]}"; do

            printf '%s\t%s\t%s\t%s\t%s\n' \
                "$MODEL_NAME" \
                "$METHOD" \
                "$BRAND" \
                "$LR" \
                "$EPOCHS" >> "$MANIFEST"

            ((TASK_COUNT += 1))

        done
    done
done

if (( TASK_COUNT == 0 )); then
    echo "ERROR: No experiments configured."
    exit 1
fi

# ==================================================
# SUMMARY
# ==================================================

echo "========================================"
echo "Open-Unlearning experiment grid"
echo "========================================"
echo "Model:             $MODEL_NAME"
echo "Method:            $METHOD"
echo "Brands:            ${#BRANDS[@]}"
echo "Learning rates:    ${#LEARNING_RATES[@]}"
echo "Epochs:            ${#EPOCHS_LIST[@]}"
echo "Total experiments: $TASK_COUNT"
echo "CPUs per task:     $CPUS_PER_TASK"
echo "Memory per task:   $MEMORY_PER_TASK"
echo "Manifest:          $MANIFEST"
echo "========================================"

echo
echo "Brands:"
printf ' %s,' "${BRANDS[@]}"

echo
echo "Learning rates:"
printf ' %s,' "${LEARNING_RATES[@]}"

echo
echo "Epochs:"
printf ' %s,' "${EPOCHS_LIST[@]}"

echo

if [[ "$DRY_RUN" == "true" ]]; then
    echo "DRY_RUN=true: jobs will NOT be submitted."
    exit 0
fi

# ==================================================
# SUBMIT SLURM ARRAY
# ==================================================

ARRAY_RANGE="0-$((TASK_COUNT - 1))"

echo "Submitting uncapped Slurm array: $ARRAY_RANGE"

JOB_ID="$(
    sbatch --parsable \
        --array="$ARRAY_RANGE" \
        --cpus-per-task="$CPUS_PER_TASK" \
        --mem="$MEMORY_PER_TASK" \
        --export="ALL,GRID_MANIFEST=$MANIFEST" \
        "$ARRAY_SCRIPT"
)"

echo
echo "========================================"
echo "Submitted successfully!"
echo "Job ID:    $JOB_ID"
echo "Tasks:     $TASK_COUNT"
echo "Manifest:  $MANIFEST"
echo "========================================"
