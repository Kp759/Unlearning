#!/bin/bash
# Paired official evaluations. Array tasks 0/1 run the paper router, 2/3 add the MCF probe.
# From the semantic-unlearning directory on Wulver: sbatch relation_probe_transfer_seed1.slurm
#SBATCH --job-name=reltransfer
#SBATCH --account=yl258
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/reltransfer_%A_%a.out
#SBATCH --error=logs/reltransfer_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from semantic-unlearning}"
export PATH="/project/yl258/kp759/conda_envs/semantic_unlearning/bin:$PATH"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
datasets=(zsre mquake zsre mquake)
arms=(paper paper probe probe)
dataset=${datasets[$SLURM_ARRAY_TASK_ID]}
arm=${arms[$SLURM_ARRAY_TASK_ID]}
root=${RELATION_TRANSFER_ROOT:-outputs/relation_probe_transfer_v1}/$dataset/seed1
dest=$root/$arm
run=outputs/l16_ours_v1/$dataset/seed1/ours
mkdir -p "$dest"
echo "$dataset $arm on $(hostname), Slurm ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
result="$dest/official_${dataset}_eval.json"
if [[ -s $result ]]; then
    echo "Using completed evaluation $result"
    exit 0
fi
if [[ $arm == probe ]]; then
    python -u scripts/relation_probe_transfer.py "$dataset" --out "$root"
    run=$dest
fi
if [[ $dataset == zsre ]]; then
    options=(--zsre-path data/zsre_mend_eval.json)
else
    options=(--mquake-path data/MQuAKE-CF-3k-v2.json --allow-imperfect-direct-routing)
fi
tmp=$(mktemp -d "$dest/.official.XXXXXXXX")
python -u "scripts/evaluate_${dataset}_fact_association_embeddings_official.py" \
    --run-dir "$run" --out "$tmp/result.json" "${options[@]}" \
    --wikidata-dir data/wikidata --seed 1 --device cuda --dtype bfloat16 --batch-size 8 --local-files-only
mv "$tmp/result.json" "$result"
rmdir "$tmp"
