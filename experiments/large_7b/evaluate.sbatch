#!/bin/bash -l
#SBATCH --job-name=bridge-7b
#SBATCH --partition=ghx4
#SBATCH --account=bihk-dtai-gh
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/7b-%j.out
#SBATCH --error=logs/7b-%j.err

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
export BRIDGE_STORAGE_ROOT="${BRIDGE_STORAGE_ROOT:-/work/nvme/bihk/$USER/IT299}"
export HF_HOME="/work/nvme/bihk/$USER/hf_cache"
mkdir -p "$BRIDGE_STORAGE_ROOT" "$HF_HOME"
module load python/miniforge3_pytorch/2.11.0
conda activate base
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
srun python -u experiments/large_7b/evaluate_7b.py "$@"
