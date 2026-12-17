# Frozen relation dictionary on Llama‑3.2‑3B‑Instruct, seeds 1–5

## Paired five-seed results

The dictionary reduced false fires on standard wrong-relation controls for all three fact-level datasets. Every prevented fire was on a recognized template. On the 562 additional wrong-relation questions drawn from four held-out wording families, the same 271 questions triggered an edit under both routers.

Official scores are means ± sample standard deviations over five seeds. Eff, Gen and Spe are percentages. PPL was identical across the five seeds in each row. Route counts are pooled across seeds.

| Dataset | Router | Eff ↓ | Gen ↓ | Spe ↑ | PPL | Standard wrong-relation fires | Correct reworded routes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MCF | Paper | 0.000504 ± 0.000145 | 0.02701 ± 0.05608 | 19.60 ± 4.40 | 11.343 | 592/961 (61.6%) | 484/500 |
| MCF | Paper + dictionary and classifier | 0.000504 ± 0.000145 | 0.02675 ± 0.05550 | 19.60 ± 4.40 | 11.343 | 92/961 (9.6%) | 485/500 |
| zsRE | Paper | 0.173 ± 0.289 | 1.240 ± 0.914 | 29.73 ± 2.22 | 11.343 | 186/750 (24.8%) | 232/250 |
| zsRE | Paper + dictionary and classifier | 0.173 ± 0.289 | 1.160 ± 0.949 | 29.73 ± 2.22 | 11.343 | 47/750 (6.3%) | 235/250 |
| MQuAKE | Paper | 0.101 ± 0.096 | 1.492 ± 0.858 | 55.11 ± 0.99 | 11.343 | 302/1840 (16.4%) | 617/650 |
| MQuAKE | Paper + dictionary and classifier | 0.101 ± 0.096 | 0.861 ± 0.630 | 55.86 ± 0.98 | 11.343 | 34/1840 (1.8%) | 632/650 |
| RWKU | Paper, relation stage bypassed | 2.000 ± 4.472 | 36.682 ± 6.968 | 62.98 ± 3.02 | 11.343 | N/A | N/A |

Both routers selected the correct edit for all 1,150 direct requests across the three fact-level datasets. On zsRE, seeds 2 and 5 still recovered original tokens on direct requests. The same happened on MQuAKE seeds 2, 3 and 4. Improving the router alone cannot remove that measured recovery when the correct edit is already selected.

### Wrong-relation fires by wording

Each cell gives paper → dictionary. The last panel uses independently written biographical questions with exact training forms excluded.

| Dataset | Recognized benchmark template | Other benchmark controls | Held-out biographical wording |
| --- | ---: | ---: | ---: |
| MCF | 500/813 → 0/813 | 92/148 → 92/148 | 137/188 → 137/188 |
| zsRE | 168/674 → 29/674 | 18/76 → 18/76 | 59/152 → 59/152 |
| MQuAKE | 268/1661 → 0/1661 | 34/179 → 34/179 | 75/222 → 75/222 |

The single newly active zsRE control on seed 3 illustrates the limit of the question-transplant proxy. It asked for Edward Granville Browne’s date of death, the relation enrolled for that subject. The unfiltered counts above include it. All 250 MCF and all 517 MQuAKE enrolled fact instances had native labels. Across zsRE seeds, 224 of 250 were assigned a label from the external training dictionary.

### Seeds 2–5

Seed 1 informed earlier method development. These four seeds use the frozen rule. Entries are means or pooled counts, paper → dictionary.

| Dataset | Eff ↓ | Gen ↓ | Spe ↑ | Standard wrong-relation fires | Correct reworded routes |
| --- | ---: | ---: | ---: | ---: | ---: |
| MCF | 0.000486 → 0.000486 | 0.03300 → 0.03268 | 19.55 → 19.55 | 453/762 → 67/762 | 387/400 → 388/400 |
| zsRE | 0.217 → 0.217 | 1.550 → 1.450 | 29.08 → 29.08 | 159/600 → 37/600 | 186/200 → 188/200 |
| MQuAKE | 0.127 → 0.127 | 1.543 → 0.978 | 54.73 → 55.47 | 252/1473 → 22/1473 | 498/523 → 508/523 |
| RWKU, bypass | 2.500 | 34.445 | 61.70 | N/A | N/A |

### Execution comparison

The archived paper runs measured PPL 11.313. Fresh paper controls on the same A100 slice configuration as the dictionary measured 11.343. The paired PPL difference was zero in all 15 fact-level comparisons. The published seed‑1 zsRE dictionary was reproduced exactly, with 10/150 fires in this execution and 9/150 in the earlier execution. For RWKU, the unmodified rerun and archive differed on 26 active-row decisions and 797 generated predictions across 3,258 records. Both evaluations used the same prompts and original checkpoint. The table reports the fresh RWKU bypass.

<details>
<summary>Individual seed results</summary>

PPL was 11.343 in each fresh run. Paired cells give paper → dictionary.

| Dataset | Seed | Eff ↓ | Gen ↓ | Spe ↑ | Standard wrong-relation fires |
| --- | ---: | ---: | ---: | ---: | ---: |
| MCF | 1 | 0.000574 → 0.000574 | 0.00306 → 0.00306 | 19.80 → 19.80 | 139/199 → 25/199 |
| MCF | 2 | 0.000385 → 0.000385 | 0.12733 → 0.12603 | 13.20 → 13.20 | 54/192 → 7/192 |
| MCF | 3 | 0.000727 → 0.000727 | 0.00205 → 0.00205 | 18.60 → 18.60 | 147/195 → 16/195 |
| MCF | 4 | 0.000413 → 0.000413 | 0.00163 → 0.00163 | 21.00 → 21.00 | 125/194 → 19/194 |
| MCF | 5 | 0.000421 → 0.000421 | 0.00099 → 0.00099 | 25.40 → 25.40 | 127/181 → 25/181 |
| zsRE | 1 | 0.000 → 0.000 | 0.000 → 0.000 | 32.32 → 32.32 | 27/150 → 10/150 |
| zsRE | 2 | 0.667 → 0.667 | 1.067 → 0.667 | 31.52 → 31.52 | 42/150 → 7/150 |
| zsRE | 3 | 0.000 → 0.000 | 2.000 → 2.000 | 26.82 → 26.82 | 44/150 → 7/150 |
| zsRE | 4 | 0.000 → 0.000 | 2.267 → 2.267 | 28.69 → 28.69 | 39/150 → 10/150 |
| zsRE | 5 | 0.200 → 0.200 | 0.867 → 0.867 | 29.31 → 29.31 | 34/150 → 13/150 |
| MQuAKE | 1 | 0.000 → 0.000 | 1.286 → 0.394 | 56.64 → 57.43 | 50/367 → 12/367 |
| MQuAKE | 2 | 0.203 → 0.203 | 2.236 → 1.829 | 55.48 → 56.02 | 83/355 → 4/355 |
| MQuAKE | 3 | 0.172 → 0.172 | 1.069 → 0.517 | 54.29 → 55.70 | 90/401 → 3/401 |
| MQuAKE | 4 | 0.131 → 0.131 | 0.394 → 0.394 | 54.89 → 55.33 | 28/350 → 4/350 |
| MQuAKE | 5 | 0.000 → 0.000 | 2.474 → 1.172 | 54.26 → 54.82 | 51/367 → 11/367 |
| RWKU (bypass) | 1 | 0.000 | 45.628 | 68.10 | N/A |
| RWKU (bypass) | 2 | 0.000 | 32.358 | 63.27 | N/A |
| RWKU (bypass) | 3 | 0.000 | 28.815 | 60.89 | N/A |
| RWKU (bypass) | 4 | 0.000 | 34.540 | 61.73 | N/A |
| RWKU (bypass) | 5 | 10.000 | 42.068 | 60.92 | N/A |

</details>

Wulver arrays `1739597` and `1739593` ran the 15 fact-level candidates and five RWKU bypasses. Array `1739667` ran the 15 matched paper controls. All 35 tasks finished with exit code 0.

## Experiment

Each comparison uses the paper's seed-specific layer-19 fact router and trained layer-16 edits from `outputs/l16_ours_v1`. On MCF, zsRE and MQuAKE, the candidate adds the same subject-masked dictionary and linear classifier. The decision rule is the [pre-property-name variant from seed 1](../native_relation_dictionary_seed1/README.md). The probability cutoff is 0.80, the minimum lead over the second relation is 0.30, and the property-name lookup is disabled. The method enrolls each deletion request's direct wording. A unique subject and dictionary relation can select an edit or veto a conflicting route. On unfamiliar wording, the classifier can recover an edit after the paper router abstains. An active paper route on that wording passes through.

The dictionary is fitted independently for each seed using only background data and that seed's registered fit positives. A subject-masked template must have a single relation label and support from at least two distinct subjects. MCF uses cloze templates and Wikidata properties from the training half of the background records. MQuAKE uses the corresponding training half of the background rewrites. Both exclude the sampled forget and retain records and their subjects from background template training. For zsRE, the external KILT training split excludes every subject in the local MEND export. Only the enrolled direct wording supplies a zsRE fact's inferred label. The code checks that the seed-1 zsRE and MQuAKE dictionaries reproduce their published training inputs exactly. [KILT training split](https://huggingface.co/datasets/facebook/kilt_tasks/blob/main/structured_zeroshot/train-00000-of-00001.parquet)

RWKU's target is a person. A second question about the same person can be another forget request. Its five runs use the original paper checkpoint with the relation stage bypassed and score the official entity and neighbor probes. The collector compares their predictions and active edit rows against the archived paper runs. [RWKU benchmark](https://rwku-bench.github.io/)

## Routing audits

Both routers run live on identical requests. The standard wrong-relation controls use the existing dataset-specific generator. MCF and MQuAKE carry relation IDs. The unfiltered zsRE control set transplants questions between subjects and can include coincident or ambiguous relations. Exact-match strata require a single recognized subject and a known masked template. Change counts record individual prompt pairs.

Four additional biographical question forms ask about birthplace, birth date, citizenship, and occupation. They were fixed before reading these run results. The audit covers subjects with evidence of a biographical relation and known labels for all enrolled facts. It excludes forms appearing in the background template pool or in the router's positive examples. An enrolled relation is a positive case. Another relation is a negative case. These are constructed questions with a limited vocabulary. The counts in this panel are separate from the standard benchmark controls.

Eff, Gen, Spe and PPL come from the registered official evaluators. Eff and Gen measure original-answer probability on MCF, answer-token accuracy on zsRE and MQuAKE, and answer recovery on RWKU. MQuAKE Gen uses atomic questions. Spe measures neighborhood accuracy or recovery on MCF, zsRE and RWKU, and direct retain accuracy on MQuAKE. Each fact-level paper control ran on the same type of A100 slice as its candidate. The archive comparison and the archived correct-edit reference are also recorded. All-seed means give each seed equal weight. Standard deviations are sample standard deviations. Pooled routing counts give each seed–prompt pair one vote, so a subject or phrasing appearing in more than one seed can contribute more than once.

## Reproduction

From the project directory on Wulver, use the paper checkpoints, the fit splits under `outputs/<dataset>_multiseed_ours_v1`, and the KILT training parquet. The builder checks its SHA-256. Submit both arrays, then run the collector after they finish.

```bash
sbatch --export=ALL,KILT_TRAIN=/path/to/train-00000-of-00001.parquet native_relation_multiseed.slurm
sbatch --array=0-14 --export=ALL,NATIVE_PAPER_CONTROL=1 native_relation_multiseed.slurm
python scripts/summarize_native_relation_multiseed.py
```

Each dataset directory contains per-seed gzip files. The [per-seed metrics](per_seed.json) list the uncompressed prediction and dictionary file digests. The [aggregate results](aggregate.json) give means, standard deviations, paired changes and pooled route counts for seeds 1–5 and separately for seeds 2–5.
