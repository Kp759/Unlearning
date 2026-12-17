#!/bin/bash
# Development seeds 6/7, step 2: cached block-19 states + probes (same format as router_diag), and the 40/40 and 40/120 data grids.
# Never reported; seeds 1-5 are the test seeds.
#SBATCH --job-name=dev_cache
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --account=yl258
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --array=0-7
#SBATCH --output=/scratch/yl258/kp759/Unlearning/semantic-unlearning/logs/dev_cache_%A_%a.out
#SBATCH --error=/scratch/yl258/kp759/Unlearning/semantic-unlearning/logs/dev_cache_%A_%a.err
set -uo pipefail
ENV_DIR=/project/yl258/kp759/conda_envs/semantic_unlearning
module load wulver 2>/dev/null || true
export PATH="$ENV_DIR/bin:$PATH" CONDA_PREFIX="$ENV_DIR" PYTHONPATH=scripts TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RWKU_CHAT_DATE_STRING="26 Jul 2024"
cd /scratch/yl258/kp759/Unlearning/semantic-unlearning
DS=(mcf zsre mquake rwku); T=$SLURM_ARRAY_TASK_ID; D=${DS[$((T % 4))]}; S=$((6 + T / 4))
OUT=outputs/router_dev_v1/$D/seed$S; R=outputs/${D}_multiseed_ours_v1/seed$S/L19/router
[[ -f $OUT/states_train.pt ]] || python -u scripts/cache_router_states.py --dataset $D --seed $S --router-recipe ours --router-dir $R \
   --out-dir $OUT --layers 19 --no-ppl --time-layers '' --max-null-generations 1 --device cuda --local-files-only || exit 4
echo DEV_CACHE_STATES_OK
GRID=outputs/router_dev_grid_v1; POOL=$GRID/$D/seed$S/pool; PREP=outputs/${D}_multiseed_ours_v1/seed$S/L19/prep; mkdir -p $POOL
[[ -f $POOL/router_rewrites.json ]] || python -u scripts/build_router_rewrites.py --prep-dir $PREP --output $POOL/router_rewrites.json \
   --n-para 20 --n-question 10 --hard-negatives 100 --device cuda --local-files-only || exit 5
FIT="--pca-dims 0 --subject-match fuzzy --max-prefix-positives 8 --negative-answer-check --negative-plausibility-delta 1.5"
for C in 40x40 40x120; do
  P=${C%x*}; N=${C#*x}; O=$GRID/$D/seed$S/p${P}_n${N}/router
  [[ -f $O/fact_association_embeddings.pt ]] && continue
  python -u scripts/fit_linear_router.py --run-dir $PREP --output-dir $O --device cuda --local-files-only \
    --threshold-policy global --min-recall 0.98 --threshold-placement-fraction 0.1 $FIT \
    --positives-per-fact $P --negatives-per-fact $N --views $POOL/router_rewrites.json --extra-negatives $POOL/router_hard_negatives.json || { echo "fit $C failed"; exit 6; }
done
echo DEV_CACHE_ALL_OK
