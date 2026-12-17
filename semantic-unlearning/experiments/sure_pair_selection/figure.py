"""Build the development graphic. The right panel is an analytic perturbation."""
from pathlib import Path
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from scipy.stats import norm

ROOT = Path("output/sure_pair_selection")
INK = "#172D40"
BLUE = "#216296"
RED = "#B94826"
DARK = "#294457"
GREEN = "#08776A"
plt.rcParams.update(
    {
        "font.size": 9.0,
        "axes.labelsize": 9.0,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#8EA1AD",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.color": DARK,
        "ytick.color": DARK,
        "text.color": INK,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "legend.frameon": False,
        "legend.fontsize": 8.3,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
    }
)


def decorate(ax, title):
    ax.set_title(title, loc="left", fontsize=10.2, fontweight="bold", color=INK, pad=12)
    ax.grid(axis="y", lw=0.65, color="#DFE6EB")
    ax.tick_params(length=2.3, pad=4)
    ax.spines["left"].set_visible(False)


def save(fig, name):
    dest = Path("paper/selection")
    dest.mkdir(exist_ok=True, parents=True)
    fig.savefig(dest / (name + ".pdf"), metadata={"CreationDate": None, "Title": name})
    fig.savefig(ROOT / (name + ".png"), dpi=200)
    plt.close(fig)


def geometry():
    data = np.load(ROOT / "development.npz", allow_pickle=False)
    f, t = data["F"][19], data["T"][19]
    mu_f, mu_t = f.mean(), t.mean()
    gamma = (mu_f - mu_t) / (f.std() + t.std())
    rho = min(mu_f / f.std(), -mu_t / t.std())
    assert gamma > 0 and rho < 0
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.5, 2.64), gridspec_kw=dict(width_ratios=[1.15, 1]))
    fig.subplots_adjust(top=0.82, left=0.078, right=0.975, bottom=0.218, wspace=0.32)
    decorate(a, "A   Observed logits at read 19")
    decorate(b, "B   Changing both spreads")
    x = np.linspace(-5.1, 11.5, 401)
    for v, c, label in [(f, BLUE, "Forget"), (t, RED, "Retain")]:
        a.hist(
            v,
            bins=np.arange(-5, 12, 1),
            density=True,
            alpha=0.18,
            color=c,
            edgecolor=c,
            linewidth=0.65,
        )
        a.plot(x, norm.pdf(x, v.mean(), v.std()), lw=1.7, color=c, label=label)
    a.axvline(0, ls=(0, (3, 2)), lw=1.1, c=DARK)
    a.text(0.28, 0.258, "cutoff", ha="left", va="center", fontsize=8.1, c=DARK)
    a.set(
        xlim=(-5.05, 11.5),
        ylim=(0, 0.286),
        ylabel="Density",
        xlabel="Calibrated logit",
        xticks=[-4, 0, 4, 8],
    )
    a.yaxis.set_major_locator(mt.MultipleLocator(0.1))
    a.legend(loc="upper right", borderaxespad=0.08, handlelength=1.45)
    c = np.linspace(0.50, 1.5, 151)
    b.axvspan(0.5, 1, facecolor="#F0F5F7", zorder=-4)
    b.axvline(1, ls=":", lw=1.1, c=DARK)
    b.axhline(0, lw=0.7, color="#869BA6")
    for y, col, label in [
        (gamma, GREEN, "Separation " + r"$\gamma$"),
        (rho, RED, "Fixed margin " + r"$\rho(0)$"),
    ]:
        b.plot(c, y / c, c=col, lw=2)
        b.scatter(1, y, s=31, edgecolors="white", linewidth=0.9, color=col, zorder=3)
        b.text(
            1.475, y / 1.475 + (0.42 if y > 0 else -0.44), label, ha="right", color=col, fontsize=8.7
        )
    b.set(
        ylim=(-1.45, 1.82),
        xlim=(0.5, 1.5),
        xticks=[0.5, 0.75, 1, 1.25, 1.5],
        yticks=[-1, 0, 1],
        xlabel=r"Spread multiplier $c$   (observed = 1)",
        ylabel="Standard deviations",
    )
    save(fig, "geometry")


def layers():
    read = np.genfromtxt(ROOT / "reader.csv", names=True, delimiter=",")
    write = np.genfromtxt(ROOT / "writer.csv", names=True, delimiter=",")
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.5, 2.7))
    fig.subplots_adjust(top=0.82, left=0.086, right=0.973, bottom=0.215, wspace=0.35)
    decorate(a, "A   Read blocks on MCF")
    decorate(b, "B   Write blocks across three datasets")
    a.axhline(0, lw=0.75, color="#9FACB4")
    a.axvline(19, c="#758896", lw=0.95, ls=":", ymax=0.865)
    b.axvline(16, c="#758896", lw=0.95, ls=":")
    for y, c, name in [
        ("gamma", GREEN, r"Separation $\gamma$"),
        ("rho", RED, r"Fixed margin $\rho(0)$"),
    ]:
        a.plot(read["R"], read[y], color=c, marker="o", ms=2.6, lw=1.4, label=name)
        a.scatter(19, read[y][19], s=40, edgecolors="white", lw=0.9, c=c, zorder=3)
    a.set(
        xlim=(-0.5, 27.6),
        ylim=(-1.36, 1.36),
        xticks=[0, 5, 10, 15, 19, 23, 27],
        yticks=[-1, -0.5, 0, 0.5, 1],
        xlabel=r"Read block $R$",
        ylabel="Standard deviations",
    )
    a.legend(loc="upper center", ncol=2, borderaxespad=0.02, handlelength=1.3, columnspacing=1.0)
    for y, c, name in [("routed", BLUE, "Learned router"), ("forced", RED, "Intended edit")]:
        b.semilogy(write["W"], write[y], color=c, marker="o", ms=2.6, lw=1.4, label=name)
        b.scatter(16, write[y][16], s=40, edgecolors="white", lw=0.9, c=c, zorder=3)
    b.set(
        xlim=(-0.45, 19.4),
        ylim=(0.00014, 1.1),
        xticks=[0, 4, 8, 12, 16, 19],
        xlabel=r"Write block $W$  (read 19)",
        ylabel="Worst RMS ratio",
    )
    b.legend(loc="lower left", borderaxespad=0.35, handlelength=1.5)
    b.yaxis.set_minor_locator(mt.NullLocator())
    save(fig, "layers")


def frontier():
    from frontier import curve, moments, solve

    z = np.load(ROOT / "development.npz", allow_pickle=False)
    x, y = z["F"][19], z["T"][19]
    signed = z["base"] - z["edited"][16]
    g, d = np.maximum(signed, 0), z["tv"][16]
    a, v = moments(x, g)
    b, w = moments(y, d)
    pooled = np.sqrt((v + w) / 2)
    separation = (a - b) / pooled
    score = np.r_[x, y]
    gain = np.r_[signed / g.sum(), np.zeros(len(y))]
    cost = np.r_[np.zeros(len(x)), d / d.sum()]
    point = [d[y >= 0].sum() / d.sum(), signed[x >= 0].sum() / g.sum()]
    rates = np.unique(np.r_[np.linspace(0, 1, 451), point[0], np.cumsum(cost[np.argsort(-score)])])
    actual = np.array([solve(score, gain, cost, u)[1] for u in rates])
    assert 0 <= actual.min() and actual.max() <= 1 + 1e-12 and np.min(np.diff(actual)) > -1e-11
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.5, 2.62))
    fig.subplots_adjust(top=0.815, bottom=0.222, left=0.073, right=0.974, wspace=0.24)
    decorate(a, "A   Changing the common spread")
    decorate(b, "B   The 3B model on MCF")
    for ax in (a, b):
        ax.set(
            xlim=(-0.01, 1.012),
            ylim=(-0.02, 1.062),
            xticks=[0, 0.25, 0.5, 0.75, 1],
            yticks=[0, 0.25, 0.5, 0.75, 1],
            xlabel="Fraction of full control drift",
        )
    a.set_ylabel("Fraction of available benefit")
    for mult, color in [(0.7, GREEN), (1, BLUE), (1.5, RED)]:
        a.plot(
            rates, curve(rates, separation / mult), lw=1.7, c=color, label=rf"$ {mult:g}\,\sigma $"
        )
    b.plot(
        rates, curve(rates, separation), color=BLUE, lw=1.75, ls=(0, (3, 1.5)), label="Gaussian fit"
    )
    b.plot(rates, actual, lw=1.75, c=GREEN, label="Empirical limit")
    b.scatter(*point, s=42, c=RED, edgecolors="white", lw=0.8, zorder=5, label="Deployed rule")
    for ax in (a, b):
        ax.legend(loc="lower right", borderaxespad=0.45, handlelength=1.5)
    save(fig, "frontier")


def depth():
    import csv
    from matplotlib.patches import Patch

    with (ROOT / "depth.csv").open() as rows:
        data = [v for v in csv.DictReader(rows) if v["unit"] == "distance"]
    fig, ax = plt.subplots(2, 3, figsize=(8.5, 3.95), sharex="col", sharey="row")
    fig.subplots_adjust(top=0.803, bottom=0.139, left=0.098, right=0.983, wspace=0.135, hspace=0.145)
    lines = []
    green, grey = "#DDF0EC", "#EDEFF4"
    for j, (ds, name) in enumerate([("mcf", "MCF"), ("zsre", "zsRE"), ("mquake", "MQuAKE")]):
        rows = [q for q in data if q["dataset"] == ds]
        assert [int(q["R"]) for q in rows] == list(range(28))
        for i in [0, 1]:
            a = ax[i, j]
            a.axvspan(13.5, 20.5, color=green, ec="none", zorder=-3)
            a.axvspan(20.5, 27.5, color=grey, ec="none", zorder=-3)
            a.grid(axis="y", lw=0.55, color="#D6E0E6")
            a.spines["left"].set_visible(False)
            a.tick_params(length=2, pad=3)
            a.set(xlim=(-0.5, 27.5), xticks=[0, 7, 14, 19, 23, 27])
            a.axvline(6.5, c="#C3CDD3", lw=0.65, ls=":")
            a.axvline(19, c="#5E7180", lw=0.7, ls=":")
            if i:
                a.set(ylim=(0.33, 1.72), yticks=[0.5, 1, 1.5], xlabel="Read block")
            else:
                a.set_title(name, fontsize=10.4, fontweight="bold", pad=7)
                a.set(ylim=(0.025, 0.46), yticks=[0.1, 0.2, 0.3, 0.4])
        for i, key, color, label, ls in [
            (0, "spread", RED, r"Spread $\sigma_F+\sigma_T$", "-"),
            (0, "gap", BLUE, r"Mean gap $\Delta$", (0, (4, 1.65))),
            (1, "gamma", GREEN, r"Margin $\gamma$", "-"),
        ]:
            y = np.array([float(q[key]) for q in rows])
            (line,) = ax[i, j].plot(
                range(28), y, c=color, marker="o", ms=2.2, lw=1.45, ls=ls, label=label
            )
            ax[i, j].scatter(
                19, y[19], s=33, color=color, zorder=6, edgecolor="white", linewidth=0.85
            )
            if j == 0:
                lines.append(line)
    ax[0, 0].set_ylabel("Distance")
    ax[1, 0].set_ylabel("Standardized gap")
    handles = lines + [
        Patch(facecolor=green, label="Blocks 14–20"),
        Patch(facecolor=grey, label="Blocks 21–27"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=5,
        bbox_to_anchor=(0.52, 0.997),
        handlelength=1.6,
        columnspacing=1.5,
        fontsize=8.3,
    )
    save(fig, "depth")


if __name__ == "__main__":
    geometry()
    layers()
    frontier()
    depth()
