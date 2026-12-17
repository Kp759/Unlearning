"""Read-block theory against observation, MCF seeds 1-5 (distance units, CV L2; as depth_seeds.py).

Per seed and block:
  gamma       (mu_F - mu_T) / (sigma_F + sigma_T)
  pred_best   Phi(gamma): Gaussian best worst-class accuracy over thresholds (Proposition 2 i)
  obs_best    observed max_t min(P(S_F >= t), P(S_T < t))
  obs_b       observed worst-class accuracy at the Gaussian midpoint b
  floor_b     gamma^2 / (1 + gamma^2): distribution-free floor at b (Proposition 2 ii)
  pred_0      Phi(rho(0)): Gaussian worst-class accuracy at the deployed cutoff (Proposition 1)
  obs_0       observed worst-class accuracy at the deployed cutoff
Outputs: output/sure_pair_selection/read_theory.csv, paper/selection/read_theory.pdf
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import norm, spearmanr  # noqa: E402

import depth_seeds as D  # noqa: E402
from figure import BLUE, GREEN, INK, RED, decorate  # noqa: E402

OUT = Path("output/sure_pair_selection")
PAPER = Path("paper/selection")
KEYS = ["gamma", "pred_best", "obs_best", "obs_b", "floor_b", "pred_0", "obs_0"]


def worst(f, t, cut):
    return min((f >= cut).mean(), (t < cut).mean())


def best_worst(f, t):
    c = np.unique(np.concatenate([f, t, [np.inf]]))
    return np.minimum((f[None] >= c[:, None]).mean(1), (t[None] < c[:, None]).mean(1)).max()


def measure():
    rows = []
    for s in range(1, 6):
        d, _ = D.load(s, "cv")
        for j in range(28):
            f, t = d["F"]["distance"][j], d["T"]["distance"][j]
            mF, mT, sF, sT = f.mean(), t.mean(), f.std(), t.std()
            g = (mF - mT) / (sF + sT)
            b = (sT * mF + sF * mT) / (sF + sT)
            rows.append(dict(
                seed=s, R=j, gamma=g, pred_best=norm.cdf(g), obs_best=best_worst(f, t),
                obs_b=worst(f, t, b), floor_b=g * g / (1 + g * g),
                pred_0=norm.cdf(min(mF / sF, -mT / sT)), obs_0=worst(f, t, 0.0),
            ))
    return rows


def main():
    rows = measure()
    with (OUT / "read_theory.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["seed", "R", *KEYS])
        w.writeheader()
        w.writerows(rows)
    A = {k: np.array([[r[k] for r in rows if r["seed"] == s] for s in range(1, 6)]) for k in KEYS}
    for s in range(5):
        print("seed", s + 1, "argmax gamma", A["gamma"][s].argmax(), "argmax obs_best", A["obs_best"][s].argmax(),
              "spearman %.2f" % spearmanr(A["pred_best"][s], A["obs_best"][s])[0],
              "MAE best %.3f" % np.abs(A["pred_best"][s] - A["obs_best"][s]).mean(),
              "MAE cutoff0 %.3f" % np.abs(A["pred_0"][s] - A["obs_0"][s]).mean())
    print("floor holds in", int((A["obs_b"] >= A["floor_b"] - 1e-12).sum()), "of", A["obs_b"].size)

    x = np.arange(28)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.95), constrained_layout=True)
    a, b, c = axes
    for ax in (a, b):
        ax.axvspan(13.5, 20.5, facecolor="#EEF4F6", zorder=-5)
        ax.axvline(19, lw=0.7, ls=":", color="#7A8D98")
        ax.set_xticks([0, 5, 10, 14, 19, 27])
        ax.set_xlabel("Read block")
    for s in range(5):
        a.plot(x, A["obs_best"][s], lw=0.7, color=GREEN, alpha=0.3)
        b.plot(x, A["obs_0"][s], lw=0.7, color=RED, alpha=0.3)
    a.plot(x, A["obs_best"].mean(0), lw=2.0, color=GREEN, label="observed, best threshold")
    a.plot(x, A["pred_best"].mean(0), lw=1.4, ls="--", color=INK, label=r"Gaussian $\Phi(\gamma)$")
    a.plot(x, A["floor_b"].mean(0), lw=1.2, ls=":", color=BLUE, label=r"floor $\gamma^2/(1+\gamma^2)$")
    a.set_ylabel("Worst-class accuracy")
    a.set_ylim(0.1, 0.9)
    a.legend(loc="lower right", fontsize=7.6)
    b.plot(x, A["obs_0"].mean(0), lw=2.0, color=RED, label="observed, deployed cutoff")
    b.plot(x, A["pred_0"].mean(0), lw=1.4, ls="--", color=INK, label=r"Gaussian $\Phi(\rho(0))$")
    b.set_ylabel("Worst-class accuracy")
    b.set_ylim(0.0, 1.0)
    b.legend(loc="upper left", fontsize=7.6)
    c.plot([0, 1], [0, 1], lw=0.7, color="#869BA6")
    c.scatter(A["pred_best"].ravel(), A["obs_best"].ravel(), s=9, color=GREEN, alpha=0.6, label="best threshold")
    c.scatter(A["pred_0"].ravel(), A["obs_0"].ravel(), s=9, marker="s", color=RED, alpha=0.5, label="deployed cutoff")
    c.set_xlim(0, 0.9)
    c.set_ylim(0, 0.9)
    c.set_xlabel("Gaussian prediction")
    c.set_ylabel("Observed")
    c.legend(loc="upper left", fontsize=7.6)
    for ax, title in zip(axes, ["A  Separation by block", "B  At the deployed cutoff", "C  Prediction vs observation"]):
        decorate(ax, title)
    for path in (PAPER / "read_theory.pdf", OUT / "read_theory.png"):
        fig.savefig(path, dpi=200)
    print("wrote", PAPER / "read_theory.pdf")


if __name__ == "__main__":
    main()
