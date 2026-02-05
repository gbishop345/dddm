#!/bin/bash
#SBATCH --job-name=qdm_train
#SBATCH --partition=machinelearning
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/home/gbishop2/quantum-diffusion-models-code/qddm_logs/train_%j.log
#SBATCH --error=/home/gbishop2/quantum-diffusion-models-code/qddm_logs/train_%j.log

# -------------------------------------------------------------------
# Script: train.sh
# Purpose: Train quantum diffusion model
# Usage: 
#   1. First run: mkdir -p /home/gbishop2/quantum-diffusion-models-code/qddm_logs
#   2. Then: sbatch train.sh
# -------------------------------------------------------------------

PROJECT_DIR="/home/gbishop2/quantum-diffusion-models-code"

# Ensure logs directory exists (in case running locally or dir was deleted)
mkdir -p "$PROJECT_DIR/qddm_logs"

cd "$PROJECT_DIR"

# Activate conda environment if not already active
if [[ "${CONDA_DEFAULT_ENV:-}" != "qdm_venv" ]]; then
    # Source conda setup (more reliable than bashrc)
    eval "$(conda shell.bash hook)"
    conda activate qdm_venv
    echo "Activated conda environment: qdm_venv"
else
    echo "Conda environment already active: qdm_venv"
fi

# Now enable strict mode after conda is set up
set -eo pipefail

# Print job info
echo "========================================"
echo "Quantum Diffusion Model Training"
echo "========================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: $(hostname)"
echo "Start time: $(date)"
echo "Python: $(which python)"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "No GPU info available"
echo "========================================"

# Run training
python -m src.trainer

echo "========================================"
echo "Training completed at $(date)"
echo "========================================"
