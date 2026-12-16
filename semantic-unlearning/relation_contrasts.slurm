#!/bin/bash
# Paired diagnostic on pre-existing native dictionary checkpoints.
#SBATCH --job-name=sure_rel
#SBATCH --account=yl258
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --array=0-14%3
#SBATCH --output=logs/sure_rel_%A_%a.out
#SBATCH --error=logs/sure_rel_%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="/project/yl258/kp759/conda_envs/semantic_unlearning/bin:$PATH"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
datasets=(mcf zsre mquake)
ds=${datasets[SLURM_ARRAY_TASK_ID / 5]}
seed=$((SLURM_ARRAY_TASK_ID % 5 + 1))
root=${SURE_NATIVE_ROOT:-outputs/native_relation_multiseed_v1}
out=outputs/relation_contrasts/$SLURM_ARRAY_JOB_ID/$ds/seed$seed.json
python -u scripts/run_relation_contrasts.py --dataset "$ds" --seed "$seed" --live-root "$root" --out "$out" "$@"
