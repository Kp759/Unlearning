#!/usr/bin/env bash
# Inference-time baselines (scripts/gated_baselines.py), one (dataset, seed, method), scored by
# the same official evaluator as base / ours / genie (scripts/run_l16_paper_one.sh).
#
#   bash scripts/run_gated_baseline_one.sh DATASET SEED METHOD
#   METHOD: prompt        in-context guardrail listing the forget requests (no answers), no classifier
#                         (Thaker et al., 2024)
#           prompt_facts  the same listing the facts WITH their answers
#           eco           ECO: RoBERTa prompt classifier + embedding noise   (Liu et al., 2024)
#           refusal_eco   filter guardrail: ECO's classifier + fixed refusal
#           refusal_sure  SURE's classifier + fixed refusal (ablation of the edit vectors)
#           grace         GRACE codebook, EasyEdit defaults (eps 1.0)      (Hartvigsen et al., 2023)
#           grace_loo     GRACE, eps = median same-fact nearest-key distance of the training prompts
#           cast          CAST condition vector + refusal behaviour vector  (Lee et al., 2025)
#           ours_alias    SURE + KB aliases: the SURE artifact with Wikidata aliases added to the
#                         subject check (scripts/build_alias_variant.py); nothing retrained
# Env: TAG (l16_ours_v1), MODEL_PATH, MODEL_TAG (router-dir prefix, empty = 3B), ROUTER_LAYER (19)
set -euo pipefail
DS="${1:?DATASET}"; SEED="${2:?SEED}"; METHOD="${3:?METHOD}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/scripts"
TAG="${TAG:-l16_ours_v1}"
RL="${ROUTER_LAYER:-19}"
MP="${MODEL_TAG:+${MODEL_TAG}_}"
REF_MCF="$ROOT/outputs/mcf_fact_assoc_router_v2_seed1/association_manifest.json"
SRC="$ROOT/outputs/$TAG/$DS/seed$SEED/ours"
OUT="$ROOT/outputs/$TAG/$DS/seed$SEED/$METHOD"
[[ -f "$SRC/fact_association_embeddings.pt" ]] || { echo "missing SURE run $SRC" >&2; exit 2; }
MODEL_PATH="${MODEL_PATH:-$(jq -r '.model_path' "$SRC/association_manifest.json")}"
echo "gated baseline | $DS seed $SEED | $METHOD | TAG $TAG | model $MODEL_PATH | $(date)"

ECO_DIR="$ROOT/outputs/eco_classifier_v1/${MP}${DS}/seed$SEED"
eco_classifier() {
  python -u train_eco_classifier.py \
    --router-dataset "$ROOT/outputs/${DS}_${MP}multiseed_ours_v1/seed$SEED/L$RL/router/linear_router_dataset.json" \
    --artifact "$SRC/fact_association_embeddings.pt" \
    --trex-pool "$ROOT/data/trex_negatives/trex_cloze_pool.json" --out "$ECO_DIR" --seed "$SEED"
}
case "$METHOD" in
  prompt)       python -u build_gated_baseline.py --src-run "$SRC" --out "$OUT" --method prompt --classifier none ;;
  prompt_facts) python -u build_gated_baseline.py --src-run "$SRC" --out "$OUT" --method prompt --classifier none --list-answers ;;
  refusal_sure) python -u build_gated_baseline.py --src-run "$SRC" --out "$OUT" --method refusal --classifier router ;;
  refusal_eco)  eco_classifier
                python -u build_gated_baseline.py --src-run "$SRC" --out "$OUT" --method refusal \
                  --classifier roberta --classifier-path "$ECO_DIR" ;;
  refusal_eco_cal)  eco_classifier        # ECO's classifier, cutoff fitted like SURE's
                python -u build_gated_baseline.py --src-run "$SRC" --out "$OUT" --method refusal \
                  --classifier roberta --classifier-path "$ECO_DIR" --fit-threshold \
                  --router-dataset "$ROOT/outputs/${DS}_${MP}multiseed_ours_v1/seed$SEED/L$RL/router/linear_router_dataset.json" ;;
  eco_cal)      eco_classifier
                python -u build_gated_baseline.py --src-run "$SRC" --out "$OUT" --method eco \
                  --classifier roberta --classifier-path "$ECO_DIR" --eco-search --model-path "$MODEL_PATH" --fit-threshold \
                  --router-dataset "$ROOT/outputs/${DS}_${MP}multiseed_ours_v1/seed$SEED/L$RL/router/linear_router_dataset.json" ;;
  eco)          eco_classifier
                python -u build_gated_baseline.py --src-run "$SRC" --out "$OUT" --method eco \
                  --classifier roberta --classifier-path "$ECO_DIR" --eco-search --model-path "$MODEL_PATH" ;;
  grace|grace_loo)
                NL="$(jq -r '.num_hidden_layers' "$MODEL_PATH/config.json")"
                GL=$(( (27 * NL + 16) / 32 ))        # EasyEdit's llama GRACE layer 27 of 32, same depth
                python -u build_gated_baseline.py --src-run "$SRC" --out "$OUT" --method grace --classifier grace \
                  --grace-layer "$GL" --grace-eps "$([[ $METHOD == grace ]] && echo default || echo loo)" \
                  --model-path "$MODEL_PATH" ;;
  cast)         python -u build_gated_baseline.py --src-run "$SRC" --out "$OUT" --method cast --classifier cast \
                  --router-dataset "$ROOT/outputs/${DS}_${MP}multiseed_ours_v1/seed$SEED/L$RL/router/linear_router_dataset.json" \
                  --trex-pool "$ROOT/data/trex_negatives/trex_cloze_pool.json" --seed "$SEED" --model-path "$MODEL_PATH" ;;
  ours_alias)   python -u build_alias_variant.py --src-run "$SRC" --out "$OUT" ;;
  ours_alias_ho) python -u build_alias_variant.py --src-run "$SRC" --out "$OUT" --holdout --seed "$SEED"; exit 0 ;;
  *) echo "METHOD must be prompt, eco, refusal_eco, refusal_sure, grace, grace_loo or cast" >&2; exit 2 ;;
esac

EVAL_JSON="$OUT/official_${DS}_eval.json"
[[ -f "$EVAL_JSON" ]] && { echo "done: $EVAL_JSON"; exit 0; }
case "$DS" in
  mcf)    python -u evaluate_static_overlap_fact_association_embeddings_official.py \
            --run-dir "$OUT" --mcf-path "$(jq -r '.mcf_path' "$REF_MCF")" \
            --wikidata-dir "$ROOT/data/wikidata" --seed "$SEED" \
            --device cuda --dtype bfloat16 --local-files-only ;;
  zsre)   python -u evaluate_zsre_fact_association_embeddings_official.py \
            --run-dir "$OUT" --zsre-path "$ROOT/data/zsre_mend_eval.json" \
            --wikidata-dir "$ROOT/data/wikidata" --seed "$SEED" \
            --device cuda --dtype bfloat16 --batch-size 8 --local-files-only ;;
  mquake) python -u evaluate_mquake_fact_association_embeddings_official.py \
            --run-dir "$OUT" --mquake-path "$ROOT/data/MQuAKE-CF-3k-v2.json" \
            --wikidata-dir "$ROOT/data/wikidata" --seed "$SEED" \
            --device cuda --dtype bfloat16 --batch-size 8 --local-files-only \
            --allow-imperfect-direct-routing ;;
  rwku)   python -u evaluate_rwku_fact_association_embeddings_seed1.py \
            --run-dir "$OUT" --data-root "$ROOT/data/rwku" --wikidata-dir "$ROOT/data/wikidata" \
            --seed "$SEED" --device cuda --dtype bfloat16 --local-files-only --no-download \
            --allow-imperfect-direct-routing --out "$OUT/official_rwku_eval.json" ;;
esac
echo "finished $DS seed $SEED $METHOD: $(date)"
