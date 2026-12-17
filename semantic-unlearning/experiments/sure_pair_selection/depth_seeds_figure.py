"""Figure for the five-seed MCF depth analysis (depth_seeds.csv, distance units, CV L2)."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from figure import BLUE, GREEN, INK, RED, decorate  # noqa: E402

OUT = Path("output/sure_pair_selection")
PAPER = Path("paper/selection")


def curves(mode="cv", unit="distance"):
    rows = [r for r in csv.DictReader((OUT / "depth_seeds.csv").open()) if r["mode"] == mode and r["unit"] == unit]
    get = lambda k: np.array([[float(r[k]) for r in rows if int(r["seed"]) == s] for s in range(1, 6)])
    return {k: get(k) for k in ("spread", "gap", "gamma")}


def main():
    c = curves()
    x = np.arange(28)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.85), constrained_layout=True)
    panels = [
        ("spread", r"Spread $\sigma_F+\sigma_T$", BLUE, "A  Spread"),
        ("gap", r"Mean gap $\mu_F-\mu_T$", RED, "B  Mean gap"),
        ("gamma", r"Margin $\gamma$", GREEN, "C  Standardised margin"),
    ]
    for ax, (key, label, col, title) in zip(axes, panels):
        y = c[key]
        ax.axvspan(13.5, 20.5, facecolor="#EEF4F6", zorder=-5)
        for s in range(5):
            ax.plot(x, y[s], lw=0.8, color=col, alpha=0.35)
        ax.plot(x, y.mean(0), lw=2.0, color=col)
        ax.axvline(19, lw=0.7, ls=":", color="#7A8D98")
        ax.set_xlabel("Read block")
        ax.set_ylabel(label)
        ax.set_xticks([0, 5, 10, 14, 19, 20, 27])
        ax.set_xticklabels(["0", "5", "10", "14", "19", "", "27"])
        decorate(ax, title)
        if key == "gamma":
            best = y.argmax(1)
            ax.scatter(best, y[np.arange(5), best], s=24, color=INK, zorder=4, edgecolors="white", linewidth=0.7,
                       label="largest per seed")
            ax.legend(loc="lower right")
    for path in (PAPER / "depth_seeds.pdf", OUT / "depth_seeds.png"):
        fig.savefig(path, dpi=200)
    print("wrote", PAPER / "depth_seeds.pdf")


if __name__ == "__main__":
    main()
