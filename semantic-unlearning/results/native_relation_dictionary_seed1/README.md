# Native relation dictionaries on zsRE and MQuAKE

## Live seed-1 results

The paper router with a dataset-specific dictionary, a linear relation classifier and a property-name lookup reached 0% original-answer recovery on both direct and reworded questions. Wrong-relation fires fell from 26 to 9 on zsRE and from 50 to 12 on MQuAKE, using identical prompts for all four routers. The property-name lookup is a seed-1 development result. [Full-precision metrics and route counts](live.json) · [Frozen replay](replay.json)

| Dataset | Router | Eff ↓ (%) | Gen ↓ (%) | Spe ↑ (%) | PPL | Wrong-relation fires | Correct reworded routes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| zsRE | Paper | 0.00 | 0.00 | 32.32 | 11.313 | 26/150 | 46/50 |
| zsRE | Paper + transferred MCF probe | 6.67 | 9.33 | 32.32 | 11.313 | 14/150 | 35/50 |
| zsRE | Paper + native dictionary and classifier | 0.00 | 0.00 | 32.32 | 11.313 | 9/150 | 47/50 |
| zsRE | Same + property names | 0.00 | 0.00 | 32.32 | 11.313 | 9/150 | 47/50 |
| MQuAKE | Paper | 0.00 | 1.29 | 56.69 | 11.313 | 50/367 | 119/127 |
| MQuAKE | Paper + transferred MCF probe | 4.27 | 11.84 | 57.60 | 11.313 | 15/367 | 99/127 |
| MQuAKE | Paper + native dictionary and classifier | 0.00 | 0.39 | 57.47 | 11.313 | 12/367 | 124/127 |
| MQuAKE | Same + property names | 0.00 | 0.00 | 57.47 | 11.313 | 12/367 | 127/127 |

Eff and Gen measure original-answer token recovery, averaged over cases. Direct routing was correct on 50/50 zsRE and 127/127 MQuAKE prompts for both native variants. On zsRE, three paraphrases produced zero original-answer recovery even though the router abstained. On MQuAKE, 17 of the 127 atomic questions had appeared verbatim in the original fact router's fit positives. With property names enabled, the router selected the correct edit on all 110 other atomic questions too.

Spe measures neighborhood accuracy on zsRE and direct retain accuracy on MQuAKE. On the 1,354 MQuAKE retain records outside the paper's forget-overlap subset, Spe rose from 66.74% to 67.66%. No previously silent wrong-relation control fired in either native variant. After excluding the two same-relation or ambiguous zsRE controls, fires fell from 24/148 to 7/148. The native variants activated zero rows in the PPL evaluation.

## Training and routing

The two classifiers use the published question wordings and the paper router's fit-positive prompts. The target questions used to score Gen, locality prompts, retain answers and wrong-relation audit prompts do not supply training labels. The original paper checkpoint supplies the per-fact heads and all layer-16 edits.

For zsRE, the local MEND export omits relation labels. The KILT training split supplies the subject, an English relation name and associated questions. After excluding every subject appearing anywhere in the local zsRE file, 136,228 KILT rows remained. Replacing the subject with a placeholder produced 785 unambiguous templates supported by at least two distinct subjects. These templates assigned relations to 42 of the 50 deletion requests using their direct wording. The other eight use the paper router on unrecognized wordings. The final table, including the target router's allowed fit examples, contains 802 templates covering 84 relation names. [KILT training file](https://huggingface.co/datasets/facebook/kilt_tasks/blob/main/structured_zeroshot/train-00000-of-00001.parquet) · [Original zsRE data description](https://nlp.cs.washington.edu/zeroshot/)

For MQuAKE, all 105 stored facts supply native Wikidata relation IDs, covering 24 distinct relations. Background training uses direct cloze templates from 980 rewrites on the training side, after removing the seed-1 sampled forget and retain instances and their subjects. The final table contains 168 templates for 35 relations. The property-name follow-up takes 37 distinct English property names from the remaining instances' triple metadata. The MQuAKE dictionary builder reads no atomic questions or multi-hop prompts.

The classifier uses multinomial logistic regression over word and character TF–IDF features of subject-masked templates. At inference, an exact enrolled deletion request selects its edit. For a single explicitly named subject, a recognized relation selects a unique matching edit or vetoes a conflicting paper route when the subject's stored relations are known. An uncertain wording keeps the paper decision. When the paper router abstains, the classifier can restore an edit if its top class matches a unique stored relation, its probability is at least 0.80 and its lead over the second class is at least 0.30.

The **property-name follow-up** also allows a rescue for four exact, subject-masked question forms built from each available property name, including “What is the [property] of [subject]?” Ambiguous names are excluded. This addition was motivated by inspecting the seed-1 replay, where three MQuAKE citizenship questions remained unrouted. The same four forms apply to every property. A check that allowed rescues on every calibration prompt found zero additional routes (458 zsRE and 858 MQuAKE prompts). That split therefore supplies no independent positive validation of the addition.

The wrong-relation controls reuse question structures from the source benchmarks. A single identifiable subject and an exact masked dictionary template were present in 132/150 zsRE controls and 314/367 MQuAKE controls. These counts qualify the result on unseen wording families.

## Reproduction

The prepared [zsRE dictionary](zsre_dictionary.json) and [MQuAKE dictionary](mquake_dictionary.json) include the enrolled fact mapping and training templates. From the project directory on Wulver, run the following commands for the trained dictionary and its property-name variant.

```bash
sbatch native_relation_seed1.slurm
sbatch --export=ALL,NATIVE_USE_PROPERTY_NAMES=1 native_relation_seed1.slurm
```

Once both arrays complete, `python scripts/summarize_native_relation_check.py` verifies the paired token decisions and packages counts and predictions. The reference paper runs and previous MCF probe are in the [transfer comparison](../relation_probe_transfer_seed1/README.md).

Wulver arrays `1739146` (dictionary and classifier) and `1739232` (property names enabled) completed with exit code 0 for both datasets. A checkpoint comparison verified every original paper tensor and metadata field across all four runs. The [zsRE](zsre/) and [MQuAKE](mquake/) directories contain the compressed live predictions and wrong-relation decisions for each variant. The full-precision results include the SHA-256 digest of each uncompressed report.

To rebuild the dictionaries and the offline replay, supply the KILT train parquet linked above and the Wulver paper checkpoint results. The script verifies the parquet SHA-256. Replay uses archived token predictions to score the interventions chosen by the router. The live evaluator runs the edits on the language model directly.

```bash
python scripts/replay_native_relation_dictionary.py --kilt /path/to/train-00000-of-00001.parquet \
    --out results/native_relation_dictionary_seed1
```
