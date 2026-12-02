#!/bin/bash
#SBATCH --job-name=native_rel
#SBATCH --account=yl258
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/native_rel_%A_%a.out
#SBATCH --error=logs/native_rel_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from semantic-unlearning}"
export PATH="/project/yl258/kp759/conda_envs/semantic_unlearning/bin:$PATH"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
datasets=(zsre mquake)
ds=${datasets[$SLURM_ARRAY_TASK_ID]}
root=outputs/native_relation_dictionary_v1
reader_options=()
if [[ ${NATIVE_USE_PROPERTY_NAMES:-0} == 1 ]]; then
    root=outputs/native_relation_property_names_v1
    reader_options=(--property-names)
fi
run=${NATIVE_RELATION_ROOT:-$root}/$ds/seed1
result=$run/official_${ds}_eval.json
if [[ -s $result ]]; then exit 0; fi
python -u scripts/run_native_relation_check.py "$ds" --run "$run" "${reader_options[@]}"
if [[ $ds == zsre ]]; then
    options=(--zsre-path data/zsre_mend_eval.json)
else
    options=(--mquake-path data/MQuAKE-CF-3k-v2.json --allow-imperfect-direct-routing)
fi
tmp=$(mktemp -d "$run/.official.XXXXXXXX")
python -u "scripts/evaluate_${ds}_fact_association_embeddings_official.py" --run-dir "$run" \
    --out "$tmp/result.json" "${options[@]}" --seed 1 --device cuda --dtype bfloat16 --batch-size 8 \
    --wikidata-dir data/wikidata --local-files-only
mv "$tmp/result.json" "$result"
rmdir "$tmp"
