#!/bin/bash
#SBATCH --job-name=qdm_test
#SBATCH --partition=machinelearning
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home/gbishop2/quantum-diffusion-models-code/qddm_logs/test_%j.log
#SBATCH --error=/home/gbishop2/quantum-diffusion-models-code/qddm_logs/test_%j.log

# -------------------------------------------------------------------
# Script: test.sh
# Purpose: Generate samples from trained model
# Usage: 
#   1. First run: mkdir -p /home/gbishop2/quantum-diffusion-models-code/qddm_logs
#   2. Then: sbatch test.sh [checkpoint_path]
# -------------------------------------------------------------------

PROJECT_DIR="/home/gbishop2/quantum-diffusion-models-code"

# Blue noise configuration (blended white/blue noise enabled by default)
USE_BLUE_NOISE=true
CHOL_PATH="$PROJECT_DIR/blue_noise_chol_matrix_16x16.pt"
GAMMA_START=0.0
GAMMA_END=3.0
GAMMA_TAU=0.2

# Ensure logs directory exists (in case running locally or dir was deleted)
mkdir -p "$PROJECT_DIR/qddm_logs"

cd "$PROJECT_DIR"

# Activate conda environment if not already active
if [[ "${CONDA_DEFAULT_ENV:-}" != "qdm_venv" ]]; then
    eval "$(conda shell.bash hook)"
    conda activate qdm_venv
    echo "Activated conda environment: qdm_venv"
else
    echo "Conda environment already active: qdm_venv"
fi

# Now enable strict mode after conda is set up
set -eo pipefail

# Get checkpoint path (argument or auto-find latest)
if [[ -n "${1:-}" ]]; then
    CHECKPOINT="$1"
else
    # Look in src/results where trainer.py saves checkpoints
    CHECKPOINT=$(find "$PROJECT_DIR/src/results" -type d -name "Params" 2>/dev/null | sort -r | head -1)
    if [[ -z "$CHECKPOINT" ]]; then
        echo "ERROR: No checkpoint found. Run training first or provide path."
        exit 1
    fi
fi

# Print job info
echo "========================================"
echo "Quantum Diffusion Model - Sampling"
echo "========================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: $(hostname)"
echo "Checkpoint: $CHECKPOINT"
echo "========================================"

# Build blue noise args if enabled
BLUE_NOISE_ARGS=""
if [[ "$USE_BLUE_NOISE" == "true" ]]; then
    BLUE_NOISE_ARGS="--use-blue-noise --chol-path $CHOL_PATH --gamma-start $GAMMA_START --gamma-end $GAMMA_END --gamma-tau $GAMMA_TAU"
    echo "Blue noise enabled: $BLUE_NOISE_ARGS"
fi

# Generate samples
python -m src.sampling \
    --checkpoint "$CHECKPOINT" \
    --model-type PQC \
    --num-samples 16 \
    --layers 2 2 2 \
    --T 10 \
    --activation \
    --output-dir "$PROJECT_DIR/Images" \
    $BLUE_NOISE_ARGS

echo "========================================"
echo "Done at $(date)"
echo "Images saved to: $PROJECT_DIR/Images/"
echo "========================================"
