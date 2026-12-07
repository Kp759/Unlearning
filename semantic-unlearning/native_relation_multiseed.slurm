#!/bin/bash
# Frozen dictionary + classifier for fact requests. RWKU reruns the original entity benchmark.
# Run from semantic-unlearning. Tasks 0–4 MCF, 5–9 zsRE, 10–14 MQuAKE, 15–19 RWKU.
#SBATCH --job-name=native_rel5
#SBATCH --account=yl258
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-19%5
#SBATCH --output=logs/native_rel5_%A_%a.out
#SBATCH --error=logs/native_rel5_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from semantic-unlearning}"
export PATH="/project/yl258/kp759/conda_envs/semantic_unlearning/bin:$PATH"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
datasets=(mcf zsre mquake rwku)
ds=${datasets[SLURM_ARRAY_TASK_ID / 5]}
seed=$((SLURM_ARRAY_TASK_ID % 5 + 1))
run=${NATIVE_RELATION_ROOT:-outputs/native_relation_multiseed_v1}/$ds/seed$seed
paper=outputs/l16_ours_v1/$ds/seed$seed/ours
if [[ ${NATIVE_PAPER_CONTROL:-0} == 1 ]]; then
    [[ $ds != rwku ]] || { echo "RWKU already uses its paper checkpoint" >&2; exit 2; }
    run=$run/paper_control
fi
mkdir -p "$run"
exec 9>"$run/.run.lock"
flock 9
report=$run/official_${ds}_eval.json
if [[ -s $report ]]; then exit 0; fi
if [[ $ds == rwku ]]; then
    source_dir=$paper
    evaluator=scripts/evaluate_rwku_fact_association_embeddings_seed1.py
    options=(--data-root data/rwku --no-download --allow-imperfect-direct-routing)
else
    source_dir=$paper
    if [[ ${NATIVE_PAPER_CONTROL:-0} != 1 ]]; then
        python -u scripts/run_native_relation_multiseed.py "$ds" "$seed" --run "$run" \
            --kilt "${KILT_TRAIN:-data/unlearning-kilt-zsre-train-119d0948.parquet}"
        source_dir=$run
    fi
    case "$ds" in
        mcf) evaluator=scripts/evaluate_static_overlap_fact_association_embeddings_official.py
             options=(--mcf-path data/multi_counterfact.json) ;;
        zsre) evaluator=scripts/evaluate_zsre_fact_association_embeddings_official.py
              options=(--zsre-path data/zsre_mend_eval.json --batch-size 8) ;;
        mquake) evaluator=scripts/evaluate_mquake_fact_association_embeddings_official.py
                options=(--mquake-path data/MQuAKE-CF-3k-v2.json --batch-size 8 --allow-imperfect-direct-routing) ;;
    esac
fi
tmp=$(mktemp -d "$run/.official.XXXXXXXX")
python -u "$evaluator" --run-dir "$source_dir" --out "$tmp/result.json" "${options[@]}" \
    --seed "$seed" --device cuda --dtype bfloat16 --wikidata-dir data/wikidata --local-files-only
mv "$tmp/result.json" "$report"
rmdir "$tmp"
