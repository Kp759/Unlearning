#!/bin/bash
# Stage 2: the paper's pipeline with classifier C3 (only the classifier differs), one dataset per task, seed 1.
#SBATCH --job-name=stage2_c3
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --account=yl258
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/yl258/kp759/Unlearning/semantic-unlearning/logs/stage2_c3_%A_%a.out
#SBATCH --error=/scratch/yl258/kp759/Unlearning/semantic-unlearning/logs/stage2_c3_%A_%a.err
set -uo pipefail
ENV_DIR=/project/yl258/kp759/conda_envs/semantic_unlearning
module load wulver 2>/dev/null || true
export PATH="$ENV_DIR/bin:$PATH" CONDA_PREFIX="$ENV_DIR" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /scratch/yl258/kp759/Unlearning/semantic-unlearning
command -v jq >/dev/null || { echo "jq not found" >&2; exit 3; }
export RWKU_CHAT_DATE_STRING="26 Jul 2024"
DS=(mcf zsre mquake rwku); D=${DS[$SLURM_ARRAY_TASK_ID]}; S=1
LIN=outputs/${D}_multiseed_ours_c3_v1/seed$S/L19/router
[ -f $LIN/fact_association_embeddings.pt ] || python -u scripts/build_c3_router.py --dataset $D --out $LIN || exit 4
cp -n scripts/run_l16_paper_one.sh scripts/run_l16_paper_one_c3.sh 2>/dev/null
sed 's/ours|ours_gate|ours_gate_rel|ours_data|ours_data2)/ours|ours_gate|ours_gate_rel|ours_data|ours_data2|ours_c3)/' scripts/run_l16_paper_one.sh > scripts/run_l16_paper_one_c3_$D.sh
ONEPASS=1 WRITE_LAYER=16 ROUTER_LAYER=19 ROUTER_RECIPE=ours_c3 TAG=l16_ours_c3_v1 BASE_FROM=l16_ours_v1 BUILD_ROUTERS=0 BASELINES= bash scripts/run_l16_paper_one_c3_$D.sh $D $S || exit 5
sed 's#outputs/robustness_v1#outputs/robustness_c3_v1#' scripts/robustness_eval.py > scripts/robustness_eval_c3_$D.py
python -u scripts/robustness_eval_c3_$D.py --dataset $D --seed $S --method ours --tag l16_ours_c3_v1 || exit 6
python -u scripts/robustness_eval_c3_$D.py --dataset $D --seed $S --method base --tag l16_ours_c3_v1 || exit 6
echo STAGE2_OK
