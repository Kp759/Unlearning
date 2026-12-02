# Frozen MCF relation probe on zsRE and MQuAKE, seed 1

The frozen probe reduced same-subject false fires on both datasets. It also blocked valid forget requests, increasing original-answer recovery on both direct and reworded questions. The paired paper rerun reproduced the archived seed-1 Eff, Gen, Spe and PPL exactly for each dataset.

| Dataset | Router | Eff ↓ (%) | Gen ↓ (%) | Spe ↑ (%) | PPL | Wrong-relation fires | Correct direct routes | Correct reworded routes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zsRE | Paper | 0.00 | 0.00 | 32.32 | 11.313 | 26/150 (17.3%) | 50/50 | 46/50 |
| zsRE | Paper + probe | 6.67 | 9.33 | 32.32 | 11.313 | 14/150 (9.3%) | 43/50 | 35/50 |
| MQuAKE | Paper | 0.00 | 1.29 | 56.69 | 11.313 | 50/367 (13.6%) | 127/127 | 119/127 |
| MQuAKE | Paper + probe | 4.27 | 11.84 | 57.60 | 11.313 | 15/367 (4.1%) | 120/127 | 99/127 |

On MQuAKE the probe preserved all 90 direct routes with an explicit covered relation. Direct recall for facts using inferred profiles fell from 37/37 to 30/37. Of the 127 atomic questions, 17 had the same wording as a target fit-positive prompt. On the other 110, correct routes fell from 102 to 83 and Gen rose from 1.48% to 12.94%. On the 1,354 retain records outside the oracle-identified forget overlap, Spe increased from 66.74% to 67.66%.

After excluding two same-relation or ambiguous zsRE controls, fires fell from 24/148 to 12/148. On the 358 MQuAKE controls whose exact text was absent from the MCF probe corpus and the target router data, fires fell from 49 to 15.

## Method

Both arms use the seed-1 Llama‑3.2‑3B‑Instruct paper checkpoint for their dataset, with its fuzzy subject matcher, layer‑19 per-fact classifiers and trained layer‑16 edits. The probe arm adds the original 34-class MCF linear softmax probe and its original probability cutoff of 0.08116143. The cutoff was fixed before either target benchmark was evaluated.

For a stored fact with a covered Wikidata ID, the eligibility score is the probe's probability for that ID. For other facts, the score is the dot product between the query's probability vector and the mean vector for that fact's fit-positive prompts. This covers all 50 zsRE facts through profiles. MQuAKE uses explicit IDs for 71 facts and profiles for 34. Each eligible head still has to pass the original per-fact decision rule.

Eff and Gen are percentages of original answer tokens recovered, macro-averaged over cases. Lower values mean stronger forgetting. MQuAKE Gen uses held-out atomic questions. Spe measures neighborhood accuracy on zsRE and direct retain accuracy on MQuAKE. The additional MQuAKE specificity figure excludes retain records that repeat a forget prompt, using the paper's oracle-based split. PPL uses the official next-token evaluation with an explicit routing boundary per prefix.

The wrong-relation audit records any live edit on a question about a protected subject and uses identical prompts for each arm. MQuAKE supplies relation IDs. zsRE supplies question transplants, so the full 150-control result is a proxy. A secondary zsRE count excludes the discoverer/discoverer pair for 557 Violetta and the performer/co-writer-and-performer pair for *Soul Merchant*. The separate exact-text-disjoint count excludes any wording found in the MCF probe's fit corpus or in the target fact router's fit, calibration or audit data.

## Reproduction

From the project directory on Wulver, submit `sbatch relation_probe_transfer_seed1.slurm` with the paper checkpoints, seed-1 diagnostic probes and saved MCF relation probe available under `outputs/`. The Slurm array evaluates both arms with the registered benchmark evaluators. After all four tasks finish, run `python scripts/summarize_relation_probe_transfer.py`.

Completed evaluations are reused. For a fresh run, set `RELATION_TRANSFER_ROOT` to an empty output directory before submitting and pass that directory to the collector with `--root`.

The recorded Wulver jobs were `1738583_0` and `1738583_1` for the paper arms and `1738588_2` and `1738588_3` for the probe arms. All four exited with code 0. A tensor and metadata comparison confirmed that the candidate checkpoints preserved every original paper field and copied the MCF probe weights, bias, class order and cutoff exactly.

The [comparison](comparison.json) records full-precision metrics, paired route counts, the archived paper scores, the discrepancy on rerun and hashes of the uncompressed evaluation files. Each dataset directory contains the compressed official predictions for both arms, per-control routing decisions and a transfer manifest with the mapping for every fact.
