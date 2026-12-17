"""MCF depth analysis over seeds 1-5 (Llama-3.2-3B-Instruct). Written before seeds 2-5 were scored.

Inputs: outputs/margin_theory_v1/mcf/seed{1..5}/scores*.pt (per-block refit, L2 by CV, the seed-1
pipeline) and outputs/margin_theory_v1/mcf/seed{1..5}/fixed_l2/scores.pt (one L2 = 1e-4 at every
block). Prompts per seed: held-out paraphrases with one eligible head that is the intended one (F)
and constructed same-subject other-relation controls with one eligible head (T), as in depth.py.

Pre-declared comparisons (primary unit: signed distance S/||w||, CV L2; the others are checks):
  T1  selection rule: the block maximising gamma = (mu_F - mu_T) / (sigma_F + sigma_T) per seed,
      the share of subject resamples it wins, and whether it lies in 14-20.
  T2  margin by group of blocks: mean gamma over 14-20 minus 21-27 and minus 0-13.
  T3  spread by group: mean sigma_F + sigma_T over 14-20 minus 21-27 and minus 0-13.
  T4  decomposition: log(gamma_a / gamma_b) = log(gap_a / gap_b) - log(spread_a / spread_b),
      using group means of the per-block quantities.
Each difference gets a central 95% range from 2,000 resamples of subjects (all of a subject's
prompts and all blocks together). Spread relative to the gap, (sigma_F + sigma_T) / gap, equals
1 / gamma and is reported as such; it is not a separate finding.
"""
from pathlib import Path

import numpy as np

from scores_numpy import readpt
from nominate import OUT, sha, write_csv

ROOT = Path("outputs/margin_theory_v1/mcf")
SEEDS = range(1, 6)
DEPTHS = range(28)
GROUPS = {"early": (0, 13), "middle": (14, 20), "late": (21, 27)}
DRAWS = 2000


def load(seed, mode):
    paths = (
        sorted((ROOT / f"seed{seed}").glob("scores*.pt"))
        if mode == "cv"
        else [ROOT / f"seed{seed}" / "fixed_l2" / "scores.pt"]
    )
    layers, first = {}, None
    for p in paths:
        cache = readpt(p)
        assert cache["seed"] == seed
        if first is None:
            first = cache
        for sec in ("eval", "null"):
            assert first["probes"][sec] == cache["probes"][sec]
            np.testing.assert_array_equal(first["eligible"][sec], cache["eligible"][sec])
        layers.update(cache["per_layer"])
    assert set(layers) == set(DEPTHS), (seed, mode, sorted(layers))
    out, subject = {"l2": np.array([layers[j]["l2"] for j in DEPTHS])}, {}
    for sec, group in [("eval", "F"), ("null", "T")]:
        rows = first["probes"][sec]
        names = {"forget_paraphrase", "forget_atomic_gen"} if group == "F" else {"null_protected_other_relation"}
        ids = [i for i, r in enumerate(rows) if r["group"] in names and first["eligible"][sec][i].sum() == 1]
        heads = first["eligible"][sec][ids].argmax(1)
        if group == "F":
            keep = [k for k, (i, h) in enumerate(zip(ids, heads)) if h in rows[i]["true_facts"]]
            ids, heads = [ids[k] for k in keep], heads[keep]
        groups = []
        for i, h in zip(ids, heads):
            name = " ".join(first["facts"][h]["subject"].casefold().split())
            groups.append(subject.setdefault(name, len(subject)))
        logit = np.array(
            [layers[j]["sections"][sec]["best_logit"][ids].astype(float) - layers[j]["threshold"] for j in DEPTHS]
        )
        norm = np.array([layers[j]["w_norm"][heads] for j in DEPTHS], dtype=float)
        out[group] = {"logit": logit, "distance": logit / norm}
        out[group + "_group"] = np.array(groups)
    out["subjects"] = len(subject)
    return out, [str(p) for p in paths]


def moments(x, w):
    mu = w @ x.T / w.sum(1, keepdims=True)
    sd = np.sqrt(np.maximum(0, w @ (x * x).T / w.sum(1, keepdims=True) - mu**2))
    return mu, sd


def metrics(d, unit, mult):
    (a, s), (b, t) = (moments(d[k][unit], mult[:, d[k + "_group"]]) for k in "FT")
    spread, gap = s + t, a - b
    return dict(mu_F=a, mu_T=b, sigma_F=s, sigma_T=t, spread=spread, gap=gap, gamma=gap / spread,
                rho0=np.minimum(a / s, -b / t))


def group_mean(x, g):
    lo, hi = GROUPS[g]
    return x[:, lo : hi + 1].mean(1)


def main():
    rng = np.random.default_rng(20261216)
    per_block, tests, sources = [], [], {}
    for mode in ("cv", "fixed"):
        for seed in SEEDS:
            d, paths = load(seed, mode)
            for p in paths:
                sources[p] = sha(Path(p))
            n = d["subjects"]
            mult = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), DRAWS)])
            for unit in ("distance", "logit"):
                m = metrics(d, unit, mult)
                wins = np.bincount(m["gamma"][1:].argmax(1), minlength=28) / DRAWS
                best = int(m["gamma"][0].argmax())
                base = dict(mode=mode, seed=seed, unit=unit, nF=d["F"][unit].shape[1], nT=d["T"][unit].shape[1], subjects=n)
                for j in DEPTHS:
                    per_block.append(dict(**base, R=j, l2=d["l2"][j], win_share=wins[j], **{k: v[0, j] for k, v in m.items()}))
                row = dict(**base, argmax=best, argmax_in_middle=int(14 <= best <= 20), win_19=wins[19],
                           win_middle=wins[14:21].sum(), rank_19=int((m["gamma"][0] > m["gamma"][0, 19]).sum()) + 1)
                for a, b in (("middle", "late"), ("middle", "early")):
                    for k in ("gamma", "spread", "gap"):
                        diff = group_mean(m[k], a) - group_mean(m[k], b)
                        row[f"{k}_{a}_minus_{b}"] = diff[0]
                        row[f"{k}_{a}_minus_{b}_lo"], row[f"{k}_{a}_minus_{b}_hi"] = np.quantile(diff[1:], [0.025, 0.975])
                    lg = np.log(group_mean(m["gap"], a)[0] / group_mean(m["gap"], b)[0])
                    ls = np.log(group_mean(m["spread"], a)[0] / group_mean(m["spread"], b)[0])
                    row[f"log_gap_{a}_over_{b}"], row[f"log_spread_{a}_over_{b}"] = lg, ls
                tests.append(row)
    write_csv(OUT / "depth_seeds.csv", per_block)
    write_csv(OUT / "depth_seeds_tests.csv", tests)
    (OUT / "depth_seeds_inputs.json").write_text(
        __import__("json").dumps(sources, indent=2) + "\n"
    )
    for r in tests:
        if r["unit"] == "distance":
            print(
                r["mode"], "seed", r["seed"], "argmax", r["argmax"], "win19 %.3f" % r["win_19"],
                "winMid %.3f" % r["win_middle"],
                "dGamma(mid-late) %+.3f [%+.3f,%+.3f]" % (r["gamma_middle_minus_late"], r["gamma_middle_minus_late_lo"], r["gamma_middle_minus_late_hi"]),
                "dSpread(mid-late) %+.4f [%+.4f,%+.4f]" % (r["spread_middle_minus_late"], r["spread_middle_minus_late_lo"], r["spread_middle_minus_late_hi"]),
                "dSpread(mid-early) %+.4f" % r["spread_middle_minus_early"],
            )


if __name__ == "__main__":
    main()
