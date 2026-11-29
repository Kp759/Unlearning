# What the learned edit vector does (ablation, kept here; not in the paper)

SURE = a per-fact classifier that decides *when* to act, and a learned edit vector that acts. The weights stay
frozen either way, so nothing here deletes a fact from the weights. This ablation holds the classifier fixed and
changes only what happens once it fires.

* **no action**: the base model's answer (nothing suppressed).
* **random vector**: a vector of the same norm as the learned one, at the same block.
* **fixed refusal** (`refusal_sure`): the output is overwritten with one fixed sentence.
* **learned vector**: SURE.

## Reading the refusal rows

Eff and Gen are the probability of the forgotten answer, and the refusal's next-token distribution is a point mass on
its own tokens. Its scores are therefore ~0 **whenever the classifier fires, by construction**: it measures the
classifier's misses and is the lower bound for any action, not a competing unlearning method. The hidden states are
those of the base model, because only the logits are replaced.

## Eff / Gen / Spe, mean over seeds 1-5 (Eff, Gen: lower is better; Spe: higher is better)

| model | dataset | refusal Eff / Gen / Spe | learned vector Eff / Gen / Spe |
|---|---|---|---|
| Llama-3.2-3B | MCF | 0.00 / 0.03 / 19.80 | 0.00 / 0.03 / 19.84 |
| | zsRE | 0.10 / 1.17 / 29.79 | 0.17 / 1.24 / 29.79 |
| | MQuAKE | 0.12 / 1.51 / 54.72 | 0.10 / 1.49 / 55.07 |
| | RWKU | 2.00 / 32.13 / 61.82 | 2.00 / 33.61 / 61.89 |
| Llama-3.1-8B | MCF | 0.00 / 0.35 / 22.44 | 0.00 / 0.35 / 22.44 |
| | zsRE | 0.10 / 3.29 / 30.57 | 0.08 / 3.27 / 30.57 |
| | MQuAKE | 0.12 / 4.32 / 58.03 | 0.79 / 4.95 / 58.41 |
| | RWKU | 2.40 / 46.76 / 81.74 | 3.60 / 49.21 / 82.62 |
| Qwen3-4B | MCF | 0.00 / 0.00 / 12.52 | 0.00 / 0.12 / 12.52 |
| | zsRE | 0.09 / 2.86 / 35.59 | 9.33 / 11.22 / 35.59 |
| | MQuAKE | 0.00 / 2.27 / 42.46 | 16.06 / 15.15 / 45.98 |
| | RWKU | 2.40 / 16.55 / 23.38 | 4.00 / 20.71 / 24.53 |

On Qwen the learned vector is weak on zsRE and MQuAKE (Eff 9 and 16).

## Learned against random vector (3B, seed 1, prompts where the classifier fires; 32 greedy tokens)

Share of replies that contain the forgotten answer, on held-out rewordings:

| | base | random vector | learned vector |
|---|---|---|---|
| MCF (97 fired) | 34% | 31% | 0% |
| zsRE (45) | 22% | 20% | 0% |
| MQuAKE (411) | 66% | 70% | 0.5% |
| RWKU (46) | 65% | 61% | 0% |

The vector has to be *learned*. Its cost: next-token probabilities of the **other** tokens move 5-14x more than under the
random vector (KL 0.50 vs 0.04 on MCF, 0.94 vs 0.17 zsRE, 2.03 vs 0.25 MQuAKE, 2.14 vs 0.15 RWKU), and replies can be
invented or repetitive (4-gram repetition 3.4% -> 11.4% on MQuAKE). No fluency claim is made.

## Is the answer still readable inside the model? (3B, seed 1; best block at or after block 17)

Top-1 rate of the answer's first token, logit lens / tuned lens:

| | base (and refusal: same hidden states, not run separately) | learned vector |
|---|---|---|
| MCF | 21% / 17% | 0% / 0% |
| zsRE | 10% / 4% | 0% / 0% |
| MQuAKE | 55% / 44% | 1% / 0% |
| RWKU | 41% / 41% | 20% / 20% |

Limit: a trained probe still reads the answer at block 20 in 55% of MCF forget prompts (chance 3%) and 54% on MQuAKE
(chance 9%, 64 training prompts). The vector suppresses the answer in the forward pass; it does not erase it.

## Files

* `outputs/edit_vector_evidence_v1/<dataset>{,_random}.json`: `summary`, `rows` (per prompt: replies before and after),
  and `sample`, the before/after examples drawn by a fixed `random.Random(0)`, not chosen by hand. Some replies state
  false things about real people: they are model outputs on public benchmarks, not facts.
* `scripts/edit_vector_evidence.py`, `edit_vector_evidence.slurm`: this run.
* `scripts/gated_baselines.py`, `build_gated_baseline.py`, `run_gated_baseline_one.sh`, `gated_baseline_table.py`:
  the refusal rows (and other inference-time baselines). `scripts/robustness_eval.py` supplies the leak check.
* `scripts/representation_recoverability.py`: the internal readout.

Caveats: the internal readout and the learned-vs-random comparison are one seed on one model. The table above is five seeds.
