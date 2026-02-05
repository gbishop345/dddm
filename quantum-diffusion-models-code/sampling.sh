#!/bin/bash
#SBATCH --job-name=qdm_run
#SBATCH --partition=machinelearning
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=96
#SBATCH --mem=64G
#SBATCH --output=/home/mku0001/quantum-diffusion-models-code/qdm_logs/slurm-%j.out
#SBATCH --chdir=/home/mku0001/quantum-diffusion-models-code

set -euo pipefail
mkdir -p /home/mku0001/quantum-diffusion-models-code/qdm_logs

# --- Load and activate Conda environment ---
module load anaconda
eval "$(conda shell.bash hook)"
conda activate qdm_venv

# --- Confirm environment ---
echo "Node: $(hostname)"
echo "Python: $(which python)"
python -V
nvidia-smi || echo "No GPU detected."

# --- Run program ---
python3 -m src.sampling \
  --checkpoint src/results/20251215-091304/run_1/trial_1/Params \
  --model-type PQC \
  --layers 2 2 2 \
  --num-qubits 8 \
  --T 10 \
  --output-dir Images

# --- Done ---
echo "Job complete at $(date)"

