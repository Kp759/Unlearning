#!/bin/bash -l
# Forget-answer space (logit lens of the captured before/after states), scripts/umap_answer_space.py lens.
# Needs umap_before_after.slurm's capture first. Plot locally with the "plot" step.
#   sbatch umap_answer_space.slurm               # per-block lens of the 36 prompts
#   sbatch --export=ALL,STEP=pool umap_answer_space.slurm   # output block, whole evaluation pool
#   sbatch --export=ALL,STEP=topk umap_answer_space.slurm   # top-k next tokens of the 36 prompts
#SBATCH --job-name=umap_as
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/yl258/kp759/Unlearning/semantic-unlearning/logs/umap_as_%j.out
#SBATCH --error=/scratch/yl258/kp759/Unlearning/semantic-unlearning/logs/umap_as_%j.err
set -eo pipefail
REPO=/scratch/yl258/kp759/Unlearning/semantic-unlearning
ENV_DIR=/project/yl258/kp759/conda_envs/semantic_unlearning
[[ -f "$ENV_DIR/.ready" ]] || ENV_DIR=/scratch/yl258/kp759/conda_envs/semantic_unlearning
module purge 2>/dev/null || true
module load wulver 2>/dev/null || true
module load Miniforge3 2>/dev/null || true
export PATH="$ENV_DIR/bin:$PATH" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$REPO"
for ds in mcf zsre mquake rwku; do
  python -u scripts/umap_answer_space.py ${STEP:-lens} --capture-dir "outputs/umap_before_after_v1/llama-3.2-3b/$ds" \
    --display-dir outputs/eval_umap_all_blocks_iIinxC/sure-full-eval-display \
    --cache-dir "outputs/router_diag_ours_control_v1/$ds/seed1" \
    --points "data/umap_verified/Llama-3.2-3B - Coordinates and prompts.json"
done
echo "done $(date)"
