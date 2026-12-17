#!/bin/bash -l
# The SURE model's states placed into the exact UMAP of the verified held-out 3B figure
# (scripts/umap_paper_after.py). Needs umap_before_after.slurm's capture first.
# Environments as in outputs/eval_umap_all_blocks_iIinxC/sure-full-eval-display/run.sh.
#   sbatch umap_paper_after.slurm            # array 0-3: mcf zsre mquake rwku
#SBATCH --job-name=umap_pa
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/yl258/kp759/Unlearning/semantic-unlearning/logs/umap_pa_%A_%a.out
#SBATCH --error=/scratch/yl258/kp759/Unlearning/semantic-unlearning/logs/umap_pa_%A_%a.err
set -eo pipefail
REPO=/scratch/yl258/kp759/Unlearning/semantic-unlearning
base=$REPO/outputs/eval_umap_all_blocks_iIinxC
module load Miniforge3 CUDA/12.8.0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /scratch/yl258/kp759/conda_envs/semantic_unlearning
ds=$(echo mcf zsre mquake rwku | cut -d' ' -f$(( ${SLURM_ARRAY_TASK_ID:-0} + 1 )))
common=(--dataset "$ds" --display-dir "$base/sure-full-eval-display"
        --capture-dir "$REPO/outputs/umap_before_after_v1/llama-3.2-3b/$ds"
        --points "$REPO/data/umap_verified/Llama-3.2-3B - Coordinates and prompts.json")
cd "$base/sure-full-eval-display"
echo "dataset $ds on $(hostname) $(date)"
(
export PYTHONPATH="$base/trace_deps:$base/gpu_deps:$base/trace_scripts"
for d in "$CONDA_PREFIX"/lib/python3.10/site-packages/nvidia/*/lib; do export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"; done
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
python -S -u "$REPO/scripts/umap_paper_after.py" score "${common[@]}" --cache-dir "$REPO/outputs/router_diag_ours_control_v1/$ds/seed1"
)
export NUMBA_CUDA_USE_NVIDIA_BINDING=1 PYTHONPATH="$base/gpu_deps" CUPY_CACHE_DIR="$base/cupycache"
python -S -u "$REPO/scripts/umap_paper_after.py" project "${common[@]}"
echo "done $(date)"
