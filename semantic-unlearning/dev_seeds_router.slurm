#!/bin/bash
# Development seeds for classifier round 2: the paper's router (fit only) on seeds 6 and 7. Never reported; seeds 1-5 stay the test seeds.
#SBATCH --job-name=dev_router
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --account=yl258
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --array=0-7
#SBATCH --output=/scratch/yl258/kp759/Unlearning/semantic-unlearning/logs/dev_router_%A_%a.out
#SBATCH --error=/scratch/yl258/kp759/Unlearning/semantic-unlearning/logs/dev_router_%A_%a.err
set -uo pipefail
ENV_DIR=/project/yl258/kp759/conda_envs/semantic_unlearning
module load wulver 2>/dev/null || true
export PATH="$ENV_DIR/bin:$PATH" CONDA_PREFIX="$ENV_DIR" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /scratch/yl258/kp759/Unlearning/semantic-unlearning
export RWKU_CHAT_DATE_STRING="26 Jul 2024"
DS=(mcf zsre mquake rwku); T=$SLURM_ARRAY_TASK_ID; D=${DS[$((T % 4))]}; S=$((6 + T / 4))
ONEPASS=1 WRITE_LAYER=16 ROUTER_LAYER=19 ROUTER_RECIPE=ours STOP_AFTER_ROUTER=1 BUILD_ROUTERS=1 BASELINES= TAG=dev_seeds_v1 bash scripts/run_l16_paper_one.sh $D $S && echo DEV_ROUTER_OK
