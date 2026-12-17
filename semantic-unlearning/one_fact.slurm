#!/bin/bash -l
# One-fact before/after (scripts/one_fact_capture.py), seed 1, the paper's SURE runs on the verified
# held-out prompts: 3B (R=19, W=16), Llama-3.1-8B (R=20, W=18), Qwen3-4B (R=26, W=23).
#   sbatch one_fact.slurm        # array 0-11: model x dataset
#SBATCH --job-name=one_fact
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --array=0-11
#SBATCH --output=/scratch/yl258/kp759/Unlearning/semantic-unlearning/logs/one_fact_%A_%a.out
#SBATCH --error=/scratch/yl258/kp759/Unlearning/semantic-unlearning/logs/one_fact_%A_%a.err
set -eo pipefail
REPO=/scratch/yl258/kp759/Unlearning/semantic-unlearning
ENV_DIR=/project/yl258/kp759/conda_envs/semantic_unlearning
[[ -f "$ENV_DIR/.ready" ]] || ENV_DIR=/scratch/yl258/kp759/conda_envs/semantic_unlearning
module purge 2>/dev/null || true
module load wulver 2>/dev/null || true
module load Miniforge3 2>/dev/null || true
export PATH="$ENV_DIR/bin:$PATH" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO/scripts:$REPO:${PYTHONPATH:-}"
cd "$REPO"
i=${SLURM_ARRAY_TASK_ID:-0}
DS=$(echo mcf zsre mquake rwku | cut -d' ' -f$(( i % 4 + 1 )))
if (( i < 4 )); then
  NAME=Llama-3.1-8B; TAG=paper_llama31_8b_r20_w18_ours_v1
  SNAP=/mmfs1/scratch/yl258/kp759/hf/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659
elif (( i < 8 )); then
  NAME=Qwen3-4B; TAG=paper_qwen3_4b_r26_w23_ours_v1
  SNAP=/mmfs1/scratch/yl258/kp759/hf/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c
else
  NAME=Llama-3.2-3B; TAG=l16_ours_v1
  SNAP=/mmfs1/scratch/yl258/kp759/hf/models--meta-llama--Llama-3.2-3B-Instruct/snapshots/0cb88a4f764b7a12671c53f0838cd831a0843b95
fi
OUT="outputs/umap_before_after_v1/$(echo "$NAME" | tr '[:upper:]' '[:lower:]')/$DS"
echo "$NAME $DS on $(hostname) $(date)"
python -u scripts/one_fact_capture.py --points "data/umap_verified/$NAME - Coordinates and prompts.json" \
  --dataset "$DS" --run-dir "outputs/$TAG/$DS/seed1/ours" --model-path "$SNAP" \
  --probes "outputs/router_diag_ours_control_v1/$DS/seed1/probes_eval.json" --out "$OUT"
echo "done $(date)"
