"""Exploratory reader selection on existing score tables. No model training or new test data.

Run from the repository root with Python, NumPy and SciPy. The 28-reader diagnostic uses
per-seed distance scores. The separate 12-reader transfer test uses calibrated logits.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

OUT = Path("output/sure_pair_selection")
DATASETS = ("mcf", "zsre", "mquake")
READERS = range(16, 28)


def depth_check():
    table = np.genfromtxt(OUT / "read_theory.csv", delimiter=",", names=True)
    rows = np.sort(table, order=["seed", "R"]).reshape(5, 28)
    assert np.array_equal(rows["R"], np.tile(np.arange(28), (5, 1)))
    assert np.array_equal(rows["seed"], np.repeat(np.arange(1, 6)[:, None], 28, axis=1))
    for x, y in [("gamma", "obs_best"), ("gamma", "obs_0"), ("pred_0", "obs_0")]:
        correlations = [spearmanr(a, b).statistic for a, b in zip(rows[x], rows[y])]
        print(x, y, "mean Spearman", round(np.mean(correlations), 4), "seeds", np.round(correlations, 3))


def predictions(source):
    # Slice by reader only. Ties go to the shallower block, independently of transfer outcomes.
    choices = {"fixed_19": 19}
    for column in ("gamma", "rho", "min_actual"):
        choices[column] = max(READERS, key=lambda j: float(source[j][column]))
    return choices


def transfer_check():
    with (OUT / "fit_diagnostics.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if int(r["W"]) == 16]
    index = {(r["family"], r["dataset"], int(r["seed"]), int(r["R"])): r for r in rows}
    assert len(rows) == len(index) == 2 * len(DATASETS) * 4 * len(READERS)
    results = []
    for ds in DATASETS:
        for seed in range(2, 6):
            source = {j: index["benchmark", ds, seed, j] for j in READERS}
            choices = predictions(source)
            new = {j: index["transfer", ds, seed, j] for j in READERS}
            assert len({(r["nF"], r["nT"]) for r in new.values()}) == 1
            result = dict(dataset=ds, seed=seed, nF=int(new[19]["nF"]), nT=int(new[19]["nT"]))
            for name, reader in choices.items():
                result[name + "_block"] = reader
                result[name + "_accuracy"] = float(new[reader]["min_actual"])
            results.append(result)
    with (OUT / "read_transfer.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for ds in (*DATASETS, "all"):
        group = [r for r in results if ds == "all" or r["dataset"] == ds]
        means = {k: round(100 * np.mean([r[k] for r in group]), 3)
                 for k in group[0] if k.endswith("_accuracy")}
        print(ds, "nF, nT", sum(r["nF"] for r in group), sum(r["nT"] for r in group), means)
    diff = np.array([r["rho_accuracy"] - r["min_actual_accuracy"] for r in results])
    print("rho vs empirical wins, ties, losses", (diff > 0).sum(), (diff == 0).sum(), (diff < 0).sum())
    return results


if __name__ == "__main__":
    depth_check()
    transfer_check()
