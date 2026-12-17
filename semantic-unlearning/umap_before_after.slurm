#!/bin/bash
# Before vs after SURE on the exact prompts of the verified held-out UMAP figure
# (scripts/umap_before_after.py). Seed 1, the paper's runs (outputs/l16_ours_v1); nothing is trained.
# One array task per dataset: 0 mcf, 1 zsre, 2 mquake, 3 rwku.
#   cd /scratch/yl258/kp759/Unlearning/semantic-unlearning
#   sbatch umap_before_after.slurm
# Then plot (CPU, needs umap-learn or cuML):
#   python -u scripts/umap_before_after.py plot --root outputs/umap_before_after_v1/llama-3.2-3b
#SBATCH --job-name=umap_ba
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/yl258/kp759/Unlearning/semantic-unlearning/logs/umap_ba_%A_%a.out
#SBATCH --error=/scratch/yl258/kp759/Unlearning/semantic-unlearning/logs/umap_ba_%A_%a.err

set -uo pipefail

REPO_DIR="${REPO_DIR:-/scratch/yl258/kp759/Unlearning/semantic-unlearning}"
if [[ -z "${ENV_DIR:-}" ]]; then ENV_DIR=/project/yl258/kp759/conda_envs/semantic_unlearning; [[ -f "$ENV_DIR/.ready" ]] || ENV_DIR=/scratch/yl258/kp759/conda_envs/semantic_unlearning; fi
module purge 2>/dev/null || true
module load wulver 2>/dev/null || true
module load Miniforge3 2>/dev/null || true
export PATH="$ENV_DIR/bin:$PATH"
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$REPO_DIR" || exit 1
export PYTHONPATH="$REPO_DIR/scripts:$REPO_DIR:${PYTHONPATH:-}"

DS=$(echo mcf zsre mquake rwku | cut -d' ' -f$(( ${SLURM_ARRAY_TASK_ID:-0} + 1 )))
MODEL="${MODEL:-Llama-3.2-3B}"
TAG="${TAG:-l16_ours_v1}"
OUT="outputs/umap_before_after_v1/$(echo "$MODEL" | tr '[:upper:]' '[:lower:]')/$DS"
echo "dataset $DS on $(hostname) $(date)"
python -u scripts/umap_before_after.py capture --dataset "$DS" --local-files-only \
  --points "data/umap_verified/$MODEL - Coordinates and prompts.json" \
  --run-dir "outputs/$TAG/$DS/seed1/ours" \
  --cache-dir "outputs/router_diag_ours_control_v1/$DS/seed1" \
  --out "$OUT"
echo "exit $? $(date)"
