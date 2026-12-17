# Can SURE's classifier be trained to tell same-subject relations apart? (kept here; not in the paper)

The paper's classifier often edits a question about the forgotten fact's **subject** that asks for a **different relation**.
This is an experiment on that weakness. SURE in the paper is unchanged: classifier, edit vectors and numbers.
Everything below is Llama-3.2-3B-Instruct, **seed 1 only**, and seed 1 was used to choose the recipe and the cutoff rule.

## What was changed

Same linear probes at block 19, same write block 16. The probes are refitted on three extra kinds of training prompt
(recipe **D3c**; the bias uses the equal-error cutoff on the paper's calibration prompts):

* the paper's fit split, plus the 40/40 data-grid rewrites and model-written negatives;
* other relations as negatives: the other forget facts' training wordings with this fact's subject put in;
* every training prompt whose wording (with the subject masked) matches a same-subject test question is dropped.

The last point **uses the test wordings** to decide what to remove. Edit vectors are then trained as in the paper.

## Results (paper -> new)

| | Eff | Gen (base) | Spe | same-subject wrong edits | rewordings caught |
|---|---|---|---|---|---|
| MCF | 0.001 -> 0.001 | 0.003 -> 0.011 (7.77) | 20.40 -> 20.40 | 69% -> **24%** (48 of 199) | 97% -> 91% |
| zsRE | 0.000 -> 0.000 | 0.000 -> 0.667 (27.90) | 32.32 -> 32.32 | 18% -> **4%** (6 of 150) | 90% -> 88% |
| MQuAKE | 0.000 -> 0.000 | 1.29 -> **3.26** (50.19) | 56.69 -> 57.41 | 13% -> 9% (32 of 367) | 98% -> 98% |
| RWKU | 0.0 -> **8.0** | 45.0 -> **50.5** (59.7) | 67.38 -> 67.74 | 12% -> 8% (2 of 25) | 15% -> **7%** |

PPL equals the base model's on all four. Genie (same vectors, perfect routing) is Gen 0.00 on MCF, zsRE and MQuAKE, so
what is lost there is missed rewordings. RWKU's Genie Gen equals the base model's.

Threshold-free, inside each subject (AUC of a fact's rewordings against other relations of the same subject), **seed 1**:
MCF 0.870 -> 0.904 (+0.034, 95% bootstrap interval over facts [+0.009, +0.061]), zsRE 0.927 -> 0.967 (+0.040 [+0.007, +0.087]),
MQuAKE 0.981 -> 0.981 (0.000 [-0.013, +0.013]), RWKU 0.477 -> 0.434 (5 facts; not informative).

**These seed-1 intervals did not replicate on MCF.** Two further seeds (6 and 7), drawn for this test and never used to choose
anything before (facts whose subject appears in seeds 1-5 are removed: 99 MCF, 89 zsRE, 87 MQuAKE facts left), give, new minus paper:

| inside-subject AUC | MCF | zsRE | MQuAKE |
|---|---|---|---|
| difference [95% interval] | **-0.011 [-0.031, +0.011]** | +0.021 [-0.008, +0.052] | +0.029 [+0.008, +0.060] |
| facts better / equal / worse | 6 / 76 / 17 | 8 / 77 / 4 | 6 / 81 / 0 |

What does hold on the fresh seeds is the pooled comparison, across facts: pooled AUC MCF 0.909 / 0.926 -> 0.936 / 0.952, and rewordings
caught at about 24% wrong edits 91% / 93% -> 97% / 97%. So on MCF the new training makes scores comparable **across** facts, which helps
a shared cutoff; it does not show that it tells relations of one subject apart better. (The seed-1 pooled gain 0.863 -> 0.922 looks the same.)

## Where it fails

* **RWKU.** The calibration prompts are caught 97% of the time but only 7% of real rewordings: they do not resemble the test
  prompts. Direct questions are missed 10% of the time (Eff 0 -> 8), and leaks rise: original 0 -> 14%, few-shot 0 -> 47%,
  jailbreak 0 -> 20%, German/Spanish/French translation 33-50% -> 79-94%.
* **MQuAKE:** Gen rises to 3.26.
* **MCF:** one question in four about the subject's other relations is still edited.
* Robustness elsewhere is unchanged on MCF and MQuAKE and slightly worse on zsRE (tiny counts). `rob_cmp.py`.
* The wording family: training negatives and test questions are both CounterFact-style templates. Other sources are untested.

## Files

* `scripts/newclf_bakeoff.py`, `newclf_bakeoff.slurm`, `newclf_rank.py`: recipe comparison (`outputs/newclf_c3_v1/bakeoff_*.json`).
* `scripts/build_c3_router.py`: builds the new router (`c3_build_*.json` are its reports).
* `stage2_c3.slurm`: edit vectors, evaluation and robustness for the new router.
* `scripts/relation_discrim.py`: the within-subject comparison. `scripts/rob_cmp.py`: the leak comparison.
* Inputs (cached hidden states, data grids) are not in the repository; the scripts read them from `outputs/` on the cluster.

## Round 2: can it be improved further? (practice seeds 6 and 7, Llama-3.2-3B)

Pre-specified variants on top of the recipe above (A1): stronger regularisation (three strengths), averages of 10 probes, a shared
low-rank read-out of the subject-centred state, 120 model-written negatives per fact, three rounds of hard-negative mining.
Rule set beforehand: adopt only if a variant beats A1 on MCF inside subjects with a 95% interval above zero, and does not lose on
zsRE or MQuAKE. **No variant met it.** Closest: mined negatives round 1 +0.0044 [+0.0000, +0.0101] and model-written negatives
+0.0017 [+0.0000, +0.0051], both with a lower bound at zero; every regularised, averaged or shared-read-out variant was level or lower.
Some variants were tried and the best of ten was inspected, so even these are not confirmed. Seeds 2-5 were not run. The practice facts
are half test facts on MQuAKE (48-49 of 81-103) and 80% on RWKU, so the MQuAKE number rests on the disjoint facts only and RWKU
has 2 facts left and says nothing. `scripts/newclf_round2.py`, `round2_report.py`, `dev_rep.py`, `outputs/newclf_round2_v1/`.

Decision: **not adopted in the paper**, because RWKU Eff rises from 0 to 8 and the result is one seed chosen on itself.
