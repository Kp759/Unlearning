#!/bin/bash
#SBATCH --job-name=round2
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --account=yl258
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/yl258/kp759/Unlearning/semantic-unlearning/logs/round2_%A_%a.out
#SBATCH --error=/scratch/yl258/kp759/Unlearning/semantic-unlearning/logs/round2_%A_%a.err
set -uo pipefail
ENV_DIR=/project/yl258/kp759/conda_envs/semantic_unlearning
module load wulver 2>/dev/null || true
export PATH="$ENV_DIR/bin:$PATH" CONDA_PREFIX="$ENV_DIR" PYTHONPATH=scripts TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /scratch/yl258/kp759/Unlearning/semantic-unlearning
python -u scripts/newclf_round2.py ${ARGS:?set ARGS}
