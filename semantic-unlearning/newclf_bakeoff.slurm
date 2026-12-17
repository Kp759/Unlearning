#!/bin/bash
#SBATCH --job-name=newclf_bake
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --account=yl258
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/yl258/kp759/Unlearning/semantic-unlearning/logs/newclf_%A_%a.out
#SBATCH --error=/scratch/yl258/kp759/Unlearning/semantic-unlearning/logs/newclf_%A_%a.err
set -uo pipefail
ENV_DIR=/project/yl258/kp759/conda_envs/semantic_unlearning
export PATH="$ENV_DIR/bin:$PATH" CONDA_PREFIX="$ENV_DIR" TOKENIZERS_PARALLELISM=false
cd /scratch/yl258/kp759/Unlearning/semantic-unlearning
DS=(mcf zsre mquake rwku); python -u scripts/newclf_bakeoff.py --dataset ${DS[$SLURM_ARRAY_TASK_ID]}
