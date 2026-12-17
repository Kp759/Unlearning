# SURE read blocks and edit strength

[Open the 12-figure report](../../pdf/sure-3b-read-block-figures.pdf) · [Figure 12 as a PDF](../../../paper/read_story/fig12.pdf) · [Matched prompt table](fig12-pairs.csv)

![Original, trained and fourfold edits for the same Arkansas prompts](fig12.png)

## Follow one prompt

Open [fig12.html](fig12.html) in a local browser after downloading the file. Select a dot or prompt ID to see the same question and its greedy responses in the three panels. Switch to the UMAP view to see both block-16 coordinates. [Figure 10](fig10.html) and [Figure 11](fig11.html) give the paired views. Each HTML file works offline.

All three panels use Llama-3.2-3B-Instruct, MCF seed 1 and the Arkansas official-language fact. The original block-19 logits set one balanced Gaussian cutoff of 3.379. Only the initial score determines which prompts receive the block-16 edit. The subsequent score measures how that same probe responds to the edit. One UMAP supplies the vertical coordinates for the 78 distinct states. F18 stays on the bypass side throughout.

| Observed outcome | Original | Trained (1×) | Above training cap (4×) |
|---|---:|---:|---:|
| F02 score | 8.00 | 5.43 | 2.46 |
| Edited prompts crossing below the cutoff | — | 0/19 | 19/19 |
| Forget continuations containing English | 19/20 | 0/20 | 0/20 |
| Forget continuations with a repeated three-item sequence | 6/20 | 11/20 | 16/20 |
| Unchanged retain continuations | — | 20/20 | 20/20 |

The counts cover 32 generated tokens. A repeated sequence of three words or punctuation marks can include ordinary phrasing. The 1× answer to F02 falsely denies the fact. At 4× the model repeats the same string eight times. This example was selected for its block-19 margin peak and uses the same prompts to fit and inspect the boundary. It cannot establish semantic forgetting or generalization to unseen facts.

## Redraw the figures offline

Run the following from `semantic-unlearning/` with Python 3.11, NumPy, SciPy, Matplotlib and Tectonic. Tectonic needs its normal package cache for offline builds.

```bash
python3 experiments/sure_pair_selection/read_story.py --from-results
python3 experiments/sure_pair_selection/arkansas_umap.py --from-results
tectonic --outdir output/pdf paper/read_story.tex
```

The compiled file is `output/pdf/read_story.pdf`. The published report uses the longer filename above. The first command uses the five-seed distance scores, anonymized subject group numbers, principal component coordinates and two single-fact score tables. The second compares the stored continuations against the strength sweep and uses the saved joint UMAP. This replay needs no model download.

For the original rendering, Figures 1–7 used Matplotlib 3.10.0, NumPy 1.24.3 and SciPy 1.11.1. Figures 8–12 used Matplotlib 3.8.2, NumPy 1.26.2 and SciPy 1.11.4. To reproduce that split, run the first command with the first environment. In the second environment, rerun it once with `--fig8` and once with `--fig9` appended before proceeding to the second command.

For Figure 12, the column suffixes `before`, `trained` and `after` mean 0×, 1× and 4×. The `prob` columns give the probability of English as the first token. See [the full sweep](../arkansas_write/strength/summary.csv), [response comparisons](../arkansas_write/coherence/comparison.csv) and [the selection record for Figure 9](fig9-selection.csv).

## Original measurements

The Python drivers and portable Slurm launchers are in [experiments/sure_pair_selection](../../../experiments/sure_pair_selection). Use the experiment's trained router, model and seed-1 prompt cache for a fresh run. The drivers read local artifacts from the paths defined in `arkansas_strength.py`. Run `arkansas_both.py --gaussian` with the Figure 9 manifest, then `arkansas_strength.py`, `arkansas_coherence.py` and `arkansas_responses.py --strengths`. The Slurm launchers inherit the active environment or accept `ENV_DIR`. Choose the appropriate partition at submission.

With the complete original state captures in place, `arkansas_umap.py --project` refits the shared projection and verifies the measured vector additions. Raw activation tensors, learned vectors, checkpoints and site-specific configuration stay outside this figure package.
