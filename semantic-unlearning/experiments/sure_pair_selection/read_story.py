"""Figures-only story for the read block, MCF seeds 1-5 (Llama-3.2-3B-Instruct).

Data: the per-block probe scores of depth_seeds.py (CV L2, distance units S/||w||), the subject-resampling
summaries in output/sure_pair_selection/depth_seeds*.csv and the theory check in read_theory.csv.
Pooled pictures (Figures 1 and 2) shift each seed so its control mean is 0. Figures 6 and 7 are seed 1 only:
x is the router score, y is PC1 of the unit-normalized block state (read_plane.py -> read_plane_mcf_seed1.npz).
boundary_figures and strip_grid write extra boundary-grid* and strip-grid* plots.
Figures 8 and 9 follow individual probes across 28 blocks (read_one_fact.py).
Figure 9 is selected for its peak at block 19. See fig9-selection.csv for the full search.
The block-16 edit comparisons (Figures 10–12) use arkansas_umap.py and the paired 1x and 4x runs.
Writes paper/read_story/fig{1..9}.pdf and PNG copies, including widescreen MCF
scatter and Gaussian comparisons, in output/sure_pair_selection/read_story/.
fig4-bounds.csv gives the margins, paired differences and fixed-cutoff accuracies
with pointwise subject bootstrap intervals, plus empirical Cantelli bounds.

Run from semantic-unlearning:
  python experiments/sure_pair_selection/read_story.py --from-results
With the original model evaluation caches:
  PYTHONPATH=experiments/sure_pair_selection python experiments/sure_pair_selection/read_story.py
  python experiments/sure_pair_selection/read_story.py --fig8
  python experiments/sure_pair_selection/read_story.py --fig9
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

import depth_seeds as D  # noqa: E402
from figure import INK, decorate  # noqa: E402

OUT = Path("output/sure_pair_selection")
PNG = OUT / "read_story"
PAPER = Path("paper/read_story")
# Shared by the report and the block 19–20 comparison. Dark tones mark errors in Figure 7.
TARGET, CONTROL = "#CC3036", "#1769B0"  # forget, retain
TARGET_DARK, CONTROL_DARK = "#851B23", "#0E3557"
GAP, SPREAD, MUTED, BAND = "#00876A", "#9A6A12", "#8C9BA5", "#EEF4F6"
SEEDS, BLOCKS, CHOSEN = range(1, 6), np.arange(28), 19
PICTURE = (12, 19, 25, 27)
plt.rcParams.update({"font.size": 8.6, "axes.labelsize": 8.6, "legend.fontsize": 8.0})


def save(fig, name):
    fig.savefig(PAPER / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(PNG / f"{name}.png", dpi=200)
    plt.close(fig)


def band(ax):
    ax.axvspan(13.5, 20.5, facecolor=BAND, zorder=-5, lw=0)
    ax.set_xticks([0, 5, 10, 14, 20, 27])
    ax.set_xlim(-0.6, 27.6)
    ax.set_xlabel("Read block")


def load(from_results=False):
    path = PNG / "mcf-read-distances.npz"
    if from_results:
        data = {}
        with np.load(path, allow_pickle=False) as archive:
            for s in SEEDS:
                d = {"subjects": int(archive[f"s{s}_subjects"])}
                for group in "FT":
                    d[group] = {"distance": archive[f"s{s}_{group}"]}
                    d[group+"_group"] = archive[f"s{s}_{group}_group"]
                    assert d[group]["distance"].shape == (len(BLOCKS), len(d[group+"_group"]))
                data[s] = d
    else:
        data = {s: D.load(s, "cv")[0] for s in SEEDS}
        # Keep only the scores and integer group IDs needed for paired resampling.
        arrays = {}
        for s, d in data.items():
            arrays[f"s{s}_subjects"] = d["subjects"]
            for group in "FT":
                arrays[f"s{s}_{group}"] = d[group]["distance"]
                arrays[f"s{s}_{group}_group"] = d[group+"_group"]
        PNG.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
    per = {}
    for s, d in data.items():
        f, t = d["F"]["distance"], d["T"]["distance"]
        per.setdefault("gap", []).append(f.mean(1) - t.mean(1))
        per.setdefault("spread", []).append(f.std(1) + t.std(1))
    per = {k: np.array(v) for k, v in per.items()}
    per["gamma"] = per["gap"] / per["spread"]
    # Pictures pool the five seeds after shifting each seed so that its control mean is 0 (the seeds' score
    # offsets differ; pooling them raw would add between-seed spread). Pooled gamma is then within 0.015 of the
    # per-seed mean at every pictured block.
    centre = {s: data[s]["T"]["distance"].mean(1, keepdims=True) for s in SEEDS}
    pool = {k: [np.concatenate([(data[s][k]["distance"] - centre[s])[j] for s in SEEDS]) for j in BLOCKS] for k in "FT"}
    return data, per, pool


def gauss(x, m, s):
    return stats.norm.pdf(x, m, s)


def moments(f, t):
    mF, mT, sF, sT = f.mean(), t.mean(), f.std(), t.std()
    g = (mF - mT) / (sF + sT)
    return mF, mT, sF, sT, g, (sT * mF + sF * mT) / (sF + sT)


def picture(ax, f, t, xs, bins, top, labels=True):
    """Histograms (data), moment-matched Gaussians (model), the best threshold b and each class's error tail."""
    mF, mT, sF, sT, g, b = moments(f, t)
    ax.hist(t, bins=bins, density=True, color=CONTROL, alpha=0.16, lw=0)
    ax.hist(f, bins=bins, density=True, color=TARGET, alpha=0.16, lw=0)
    gT, gF = gauss(xs, mT, sT), gauss(xs, mF, sF)
    ax.fill_between(xs, 0, gT, where=xs >= b, color=CONTROL, alpha=0.55, lw=0)
    ax.fill_between(xs, 0, gF, where=xs <= b, color=TARGET, alpha=0.55, lw=0)
    ax.plot(xs, gT, color=CONTROL, lw=1.6, label="Retain")
    ax.plot(xs, gF, color=TARGET, lw=1.6, label="Forget")
    y = 1.08 * max(gT.max(), gF.max())
    ax.axvline(b, ymax=0.95 * y / top, color=INK, lw=0.9)
    ax.annotate("", xy=(mF, y), xytext=(mT, y), arrowprops=dict(arrowstyle="<->", color=GAP, lw=1.3, shrinkA=0, shrinkB=0))
    ax.text((mF + mT) / 2, y * 1.025, f"gap {mF - mT:.3f}", color=INK, ha="center", va="bottom", fontsize=7.6)
    ax.set_ylim(0, top)
    ax.set_yticks([])
    if labels:
        ax.text(mT - 1.35 * sT, gauss(mT - 1.35 * sT, mT, sT) * 1.1, "retain\n(should bypass)", color=CONTROL,
                ha="right", va="bottom", fontsize=7.4)
        ax.text(mF + 1.35 * sF, gauss(mF + 1.35 * sF, mF, sF) * 1.1, "forget\n(should edit)", color=TARGET,
                ha="left", va="bottom", fontsize=7.4)
    return mF, mT, sF, sT, g, b


def fig1(pool):
    f, t = pool["F"][CHOSEN], pool["T"][CHOSEN]
    xs = np.linspace(-0.42, 0.66, 600)
    bins = np.linspace(-0.42, 0.66, 49)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[1.4, 1.05, 0.85]))
    a, b, c = axes
    mF, mT, sF, sT, g, mid = picture(a, f, t, xs, bins, 5.3)
    err = stats.norm.sf(g)
    a.text(0.01, 0.98, rf"$\gamma$ = gap / ($\sigma_F+\sigma_T$) = {g:.3f}" + "\n"
           + rf"shaded: errors at b, each 1$-\Phi(\gamma)$ = {err:.3f}", transform=a.transAxes, va="top",
           fontsize=7.4, color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.9), zorder=6)
    a.text(mid, 0.06, " b", color=INK, fontsize=7.6, ha="left", transform=a.get_xaxis_transform())
    a.set_xlabel("Score minus each seed’s retain mean")
    a.set_xlim(xs[0], xs[-1])

    # Include every empirical breakpoint and the fitted threshold. A uniform
    # plotting grid alone can miss the maximum of the observed step function.
    cut = np.unique(np.r_[np.linspace(-0.3, 0.55, 400), f, t, mid])
    sel = (len(f) - np.searchsorted(np.sort(f), cut, side="left")) / len(f)
    byp = np.searchsorted(np.sort(t), cut, side="left") / len(t)
    b.step(cut, sel, where="pre", color=TARGET, lw=1.3)
    b.step(cut, byp, where="pre", color=CONTROL, lw=1.3)
    b.plot(cut, stats.norm.sf(cut, mF, sF), color=TARGET, lw=1.0, ls="--")
    b.plot(cut, stats.norm.cdf(cut, mT, sT), color=CONTROL, lw=1.0, ls="--")
    worst = np.minimum(sel, byp)
    at_b = worst[np.searchsorted(cut, mid)]
    b.step(cut, worst, where="pre", color=INK, lw=2.0)
    b.axvline(mid, color=INK, lw=0.9)
    b.scatter([mid], [stats.norm.cdf(g)], s=30, color="white", edgecolors=INK, linewidths=1.2, zorder=5)
    b.text(0.44, 0.67, f"At b\nObserved\n{at_b:.2%}\nGaussian\n{stats.norm.cdf(g):.2%}",
           fontsize=7.2, color=INK, ha="center", va="top", linespacing=1.2,
           bbox=dict(facecolor="white", edgecolor="none", pad=0.7))
    b.text(-0.29, 0.86, "forget\nedited", color=TARGET, fontsize=7.2, va="top")
    b.text(0.54, 0.86, "retain\nbypassed", color=CONTROL, fontsize=7.2, ha="right", va="top")
    b.set_xlabel("Threshold t (dashed: Gaussian)")
    b.set_ylabel("Share of prompts")
    b.set_ylim(0, 1.02)

    q = np.linspace(0.01, 0.99, 99)
    zq = stats.norm.ppf(q)
    for key, col, name in (("F", TARGET, "forget"), ("T", CONTROL, "retain")):
        z = np.concatenate([(lambda v: (v - v.mean()) / v.std())(DATA[s][key]["distance"][CHOSEN]) for s in SEEDS])
        c.plot(zq, np.quantile(z, q), color=col, lw=1.6, label=f"{name}, skew {stats.skew(z):+.2f}")
    c.plot([-2.5, 2.5], [-2.5, 2.5], color=MUTED, lw=0.8)
    c.set_xlim(-2.5, 2.5)
    c.set_ylim(-3.1, 2.9)
    c.set_xlabel("Gaussian quantile")
    c.set_ylabel("Observed quantile (z)")
    c.legend(loc="lower right", fontsize=6.8, handlelength=0.8, handletextpad=0.4, borderpad=0.15)
    for ax, title in zip(axes, ["A  Scores at block 19", "B  Every threshold", "C  Gaussian fit"]):
        decorate(ax, title)
    a.grid(False)
    save(fig, "fig1")
    return dict(gamma=g, obs=worst.max(), obs_at_b=at_b, pred=stats.norm.cdf(g), mid=mid)


def fig2(pool):
    xs = np.linspace(-0.42, 0.66, 600)
    bins = np.linspace(-0.42, 0.66, 49)
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.4), constrained_layout=True, sharex=True)
    out = {}
    for ax, j in zip(axes.ravel(), PICTURE):
        # All labels use the same pooled distributions as the curves and histograms.
        _, _, sF, sT, g, b = picture(ax, pool["F"][j], pool["T"][j], xs, bins, 8.0, labels=False)
        ax.text(0.01, 0.985, rf"Retain  $\sigma_T$ = {sT:.3f}", transform=ax.transAxes,
                va="top", fontsize=7.7, color=CONTROL)
        ax.text(0.01, 0.895, rf"Forget  $\sigma_F$ = {sF:.3f}", transform=ax.transAxes,
                va="top", fontsize=7.7, color=TARGET)
        txt = (f"Combined spread {sF + sT:.3f}\n" + rf"Margin $\gamma$ = {g:.3f}"
               + f"\nGaussian error per class {stats.norm.sf(g):.1%}")
        ax.text(0.99, 0.985, txt, transform=ax.transAxes, ha="right", va="top",
                fontsize=7.6, color=INK, linespacing=1.22)
        ax.text(b, 0.055, " b", color=INK, fontsize=7.6, ha="left", transform=ax.get_xaxis_transform())
        ax.set_xlim(xs[0], xs[-1])
        decorate(ax, f"Block {j}")
        ax.grid(False)
        out[j] = g
    for ax in axes[1]:
        ax.set_xlabel("Score minus retain mean (distance units)")
    save(fig, "fig2")
    return out


def fig3(per):
    gap, spread, gamma = per["gap"], per["spread"], per["gamma"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)
    a, b = axes
    for ax in axes:
        band(ax)
        ax.set_yscale("linear")
    for y, col, name in ((gap, GAP, "Mean gap"), (spread, SPREAD, "Combined spread")):
        for seed_values in y:
            a.plot(BLOCKS, seed_values, color=col, lw=0.6, alpha=0.35)
        a.plot(BLOCKS, y.mean(0), color=col, lw=2.0, label=name)
    a.legend(loc="upper right", fontsize=7.6, handlelength=1.7, frameon=True, framealpha=0.92,
             edgecolor="none", borderpad=0.32)
    a.set_ylabel("Probe score (distance units)")
    a.set_yticks(np.arange(10, 31, 5) / 100)
    for seed_gamma in gamma:
        b.plot(BLOCKS, seed_gamma, color=INK, lw=0.6, alpha=0.3)
    b.plot(BLOCKS, gamma.mean(0), color=INK, lw=2.0)
    b.set_ylabel(r"Standardized margin $\gamma$")
    b.set_yticks(np.arange(4, 12) / 10)
    for ax, title in zip(axes, ["A  Gap and spread", "B  Margin = gap ÷ spread"]):
        decorate(ax, title)
    save(fig, "fig3")


def read_block_intervals(data):
    """Resample subjects jointly across blocks within each of the five fixed seeds."""
    rng = np.random.default_rng(20261216)
    margins, accuracies, rho0 = [], [], []
    for s in SEEDS:
        d = data[s]
        n = d["subjects"]
        mult = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), D.DRAWS)])
        metrics = D.metrics(d, "distance", mult)
        margins.append(metrics["gamma"])
        rho0.append(metrics["rho0"][0])
        # Use the original calibrated signs. Pooling centered scores moves the cutoff.
        rates = []
        for key in "FT":
            z = d[key]["distance"]
            correct = z >= 0 if key == "F" else z < 0
            w = mult[:, d[key + "_group"]]
            rates.append((w @ correct.T) / w.sum(axis=1, keepdims=True))
        accuracies.append(np.minimum(*rates))

    # Row zero is the original estimate and never enters the bootstrap percentiles.
    gamma = np.mean(margins, axis=0)
    diff = gamma[:, [CHOSEN]] - gamma
    summary = {}
    for name, values in (("gamma", gamma), ("gamma_19_minus_block", diff),
                         ("worst_accuracy_cutoff_0p5", np.mean(accuracies, axis=0))):
        summary[name] = values[0]
        summary[name + "_p025"], summary[name + "_p975"] = np.quantile(
            values[1:], [0.025, 0.975], axis=0)

    # Cantelli applies to each seed's empirical distributions at the stated threshold.
    # A nonpositive signed margin gives only the trivial bound. Average AFTER transforming.
    for name, scores in (("fitted_b", np.asarray(margins)[:, 0]), ("cutoff_0p5", rho0)):
        square = np.maximum(scores, 0.0) ** 2
        summary["empirical_cantelli_floor_" + name] = (square / (1 + square)).mean(axis=0)
    return summary


def fig4(data, per):
    summary = read_block_intervals(data)
    with (PNG / "fig4-bounds.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["block", *summary])
        for j in BLOCKS:
            writer.writerow([j, *(v[j] for v in summary.values())])

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True, constrained_layout=True)
    a, b = axes
    for ax in axes:
        band(ax)
        ax.set_yscale("linear")
        ax.set_yticks(np.arange(4, 12) / 10)
        ax.tick_params(axis="y", labelleft=True)
    g = per["gamma"]
    for seed_gamma in g:
        a.plot(BLOCKS, seed_gamma, color=INK, lw=0.7, alpha=0.32)
    a.plot(BLOCKS, g.mean(0), color=INK, lw=2.0)
    best = g.argmax(1)
    a.scatter(best, g.max(axis=1), s=26, color=GAP, edgecolors="white", linewidths=0.8, zorder=5)
    peak = g.mean(axis=0).argmax()
    label_box = dict(facecolor="white", edgecolor="none", alpha=0.94, pad=1.3)
    a.text(0.97, 0.10, f"Highest mean at block {peak} (γ = {summary['gamma'][peak]:.3f})",
           transform=a.transAxes, ha="right", fontsize=7.5, color=INK, bbox=label_box)
    a.text(0.97, 0.035, "Dots mark each seed’s highest margin", transform=a.transAxes,
           ha="right", fontsize=7.5, color=GAP, bbox=label_box)
    a.set_ylabel(r"Standardized margin $\gamma$")

    mean = summary["gamma"]
    lo, hi = summary["gamma_p025"], summary["gamma_p975"]
    b.vlines(BLOCKS, lo, hi, color="#637B8B", lw=1.2, zorder=3)
    b.scatter(BLOCKS, mean, s=16, color=INK, edgecolors="white", linewidths=0.5, zorder=4)
    b.set_ylabel(r"Mean standardized margin $\gamma$")
    b.text(0.97, 0.10, "Dots show five-seed means", transform=b.transAxes,
           ha="right", fontsize=7.5, color=INK, bbox=label_box)
    b.text(0.97, 0.035, "Bars show 95% bootstrap intervals", transform=b.transAxes,
           ha="right", fontsize=7.5, color="#485F70", bbox=label_box)
    for ax, title in zip(axes, ["A  Margins across five seeds", "B  Mean margin by block"]):
        decorate(ax, title)
    save(fig, "fig4")
    return dict(best_by_seed=best.tolist(), highest_mean_block=int(peak), highest_mean=float(mean[peak]))


def fig5():
    with (OUT / "read_theory.csv").open() as stream:
        rows = {(int(r["seed"]), int(r["R"])): r for r in csv.DictReader(stream)}
    pred, obs = (np.array([[float(rows[s, j][key]) for j in BLOCKS] for s in SEEDS])
                 for key in ("pred_best", "obs_best"))
    mae = np.abs(pred - obs).mean(1)
    rho = [stats.spearmanr(p, o)[0] for p, o in zip(pred, obs)]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.5, 1]))
    a, b = axes
    band(a)
    for seed_obs in obs:
        a.plot(BLOCKS, seed_obs, color=GAP, lw=0.6, alpha=0.35)
    a.plot(BLOCKS, obs.mean(0), color=GAP, lw=2.0, label="Observed mean")
    a.plot(BLOCKS, pred.mean(0), color=INK, lw=1.3, ls="--", label=r"Mean Gaussian prediction $\Phi(\gamma)$")
    a.legend(loc="lower right", fontsize=7.5, frameon=True, edgecolor="none",
             framealpha=0.93, handlelength=1.9, borderpad=0.45)
    a.set_ylabel("Best worst-class accuracy")
    a.set_ylim(0.6, 0.89)
    b.plot([0.6, 0.89], [0.6, 0.89], color=MUTED, lw=0.8)
    b.scatter(pred.ravel(), obs.ravel(), s=10, color=GAP, alpha=0.7, lw=0, zorder=3)
    b.set_xlim(0.6, 0.89)
    b.set_ylim(0.6, 0.89)
    b.set_aspect("equal", adjustable="box")
    b.set_xlabel(r"Gaussian prediction $\Phi(\gamma)$")
    b.set_ylabel("Observed")
    b.text(0.03, 0.97, f"{obs.size} comparisons\nMean absolute error {mae.mean():.4f}",
           transform=b.transAxes, va="top", fontsize=7.2, color=INK,
           bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    b.text(0.97, 0.05, f"Rank correlation by seed\n{min(rho):.2f}–{max(rho):.2f}",
           transform=b.transAxes, ha="right", va="bottom", fontsize=7.2, color=INK,
           bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    for ax, title in zip(axes, ["A  Accuracy by read block", "B  Each block and seed"]):
        decorate(ax, title)
    save(fig, "fig5")
    return dict(mae=(mae.min(), mae.max()), rho=(min(rho), max(rho)))


def side(f, t, b):
    """Observed worst-class accuracy at b and the per-class error shares."""
    miss, fire = (f < b).mean(), (t >= b).mean()
    return min(1 - miss, 1 - fire), miss, fire


def grid_header(fig, axes, title):
    """Dataset and legend for the stand-alone 16:9 figures."""
    fig.text(0.059, 0.976, title, color=INK, fontsize=13, va="top", fontweight="bold")
    fig.text(0.059, 0.932, "Llama-3.2-3B-Instruct, seeds 1–5", color="#475E6B", fontsize=8.5, va="top")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, bbox_to_anchor=(0.996, 0.976),
               fontsize=9.25, markerscale=1.65, handlelength=1.65, handletextpad=0.42, columnspacing=1.3)


def grid_label(ax, block, right):
    chosen = block == CHOSEN
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(GAP if chosen else "#D5DEE3")
        spine.set_linewidth(1.1 if chosen else 0.48)
    ax.set_title(f"Block {block}", loc="left", pad=3.5, fontsize=7.8,
                 color=GAP if chosen else INK, fontweight="bold")
    ax.set_title(right, loc="right", pad=3.5, fontsize=7.2,
                 color=GAP if chosen else "#475E6B")


def fig6_difference(fig, fits, portrait):
    """Compare the two adjacent readers on the same pooled data as the scatter panels."""
    def quantities(block):
        mf, mt, sf, st, gamma, _ = fits[block]
        return np.array([mf - mt, sf + st, gamma])

    left, right = quantities(CHOSEN), quantities(CHOSEN + 1)
    percent = 100 * (right / left - 1)
    delta = right[2] - left[2]
    # Relative changes share a zero line. The signed difference in gamma is in margin units.
    start = 0.032 if portrait else 0.059
    top = 0.115 if portrait else 0.137
    fig.text(start, top, f"Block {CHOSEN + 1} vs. block {CHOSEN}", color=INK,
             fontsize=9.3 if portrait else 11.5, fontweight="bold", va="center")
    fig.text(start, top * 0.67, f"γ changes from {left[2]:.4f} to {right[2]:.4f}",
             color=INK, fontsize=7.8 if portrait else 9.3, va="center")
    fig.text(start, top * 0.34, f"Δγ = {delta:+.4f}  ({percent[2]:+.2f}%)".replace("-", "−"),
             color=GAP, fontsize=8.2 if portrait else 10, fontweight="bold", va="center")

    pos = [0.59, 0.011, 0.402, 0.118] if portrait else [0.479, 0.018, 0.509, 0.143]
    ax = fig.add_axes(pos, label="relative_changes")
    y = np.array([2, 1, 0])
    ax.barh(y, percent, height=.50, color=[INK, SPREAD, GAP], lw=0)
    ax.axvline(0, lw=0.78, color=INK)
    ax.set(xlim=(-2.28, 5.85), ylim=(-.5, 2.5), yticks=y,
           yticklabels=["Mean gap", "Combined spread", "Margin γ"], xticks=[])
    size = 7.8 if portrait else 9.2
    ax.tick_params(axis="y", length=0, pad=3, labelsize=size, colors=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    for row, change in zip(y, percent):
        sign = 1 if change >= 0 else -1
        ax.annotate(f"{change:+.2f}%".replace("-", "−"), (change, row), xytext=(3*sign, 0),
                    textcoords="offset points", va="center", ha="left" if sign > 0 else "right",
                    color=INK, fontsize=size, fontweight="bold")


def boundary_grid(sample, fits, columns):
    """Compare the same prompts on common axes, with differences relative to block 19."""
    rows = len(BLOCKS) // columns
    portrait = columns == 4
    fig, axes = plt.subplots(rows, columns, figsize=(7.0, 8.0) if portrait else (12.0, 6.75),
                             sharex=True, sharey=True)
    if portrait:
        fig.subplots_adjust(left=0.096, right=0.993, top=0.937, bottom=0.210, hspace=0.438, wspace=0.13)
    else:
        fig.subplots_adjust(left=0.061, right=0.991, top=0.866, bottom=0.247, hspace=0.35, wspace=0.11)

    xlim, ylim = (-0.225, 0.38), (-0.365, 0.235)
    x = np.array(xlim)
    for j, ax in zip(BLOCKS, axes.flat):
        gamma, b = fits[j][-2:]
        for key, color, marker, size, label in (
            ("T", CONTROL, "^", 14, "Retain (negative)"),
            ("F", TARGET, "o", 11, "Forget (positive)"),
        ):
            mean, change = sample[key]
            ax.scatter(mean, change[j], color=color, marker=marker, s=size, edgecolors="white",
                       linewidths=0.36, label=label, zorder=3)

        # x + y = s_j for each prompt. Only the score at block j determines its side of the line.
        ax.fill_between(x, ylim[0], b - x, color=CONTROL, alpha=0.055, lw=0)
        ax.fill_between(x, b - x, ylim[1], color=TARGET, alpha=0.055, lw=0)
        ax.plot(x, b - x, color=INK, lw=0.95, label="Gaussian boundary (edit above, bypass below)", zorder=2)
        ax.set(xlim=xlim, ylim=ylim)
        ticks = [-0.2, 0, 0.2]
        tick_labels = ["−0.2", "0", "0.2"]
        ax.set_xticks(ticks, tick_labels)
        ax.set_yticks(ticks, tick_labels)
        ax.tick_params(length=2, pad=2, labelsize=6.8, width=0.45,
                       bottom=j >= len(BLOCKS) - columns, left=j % columns == 0)
        grid_label(ax, j, f"γ {gamma:.3f}   b {b:.3f}")
        diff = gamma - fits[CHOSEN][-2]
        label = "Reference" if j == CHOSEN else f"Δγ {diff:+.4f}".replace("-", "−")
        ax.text(.039, .038, label, transform=ax.transAxes, va="bottom", ha="left",
                fontsize=6.4 if portrait else 7.1, color=GAP if j == CHOSEN else "#43596A")

    fig.supxlabel("Mean score for the same prompt across all 28 blocks", y=0.156 if portrait else .184,
                  fontsize=8.6 if portrait else 9, color=INK)
    fig.supylabel("Block score minus the prompt’s mean score", x=0.007, y=.574 if portrait else .557,
                  fontsize=9, color=INK)
    if portrait:
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.52, 1.003),
                   fontsize=8.25, markerscale=1.65, handlelength=1.55, handletextpad=0.38, columnspacing=1.35)
    else:
        grid_header(fig, axes, "MCF boundaries across 28 read blocks")
        fig.text(.257, .932, "Δγ is the margin difference from block 19", fontsize=8.5,
                 color=INK, va="top")
    fig6_difference(fig, fits, portrait)
    return fig


def gaussian_grid(pool):
    """Show both fitted one-dimensional densities on the same axes in each block."""
    fig, axes = plt.subplots(4, 7, figsize=(12, 6.75), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.061, right=0.991, top=0.866, bottom=0.085, hspace=0.30, wspace=0.11)
    xs = np.linspace(-0.43, 0.63, 540)
    for j, ax in zip(BLOCKS, axes.flat):
        f, t = pool["F"][j], pool["T"][j]
        mf, mt, sf, st, gamma, b = moments(f, t)
        for m, s, col, label in ((mt, st, CONTROL, f"Retain (n = {len(t)})"),
                                 (mf, sf, TARGET, f"Forget (n = {len(f)})")):
            density = gauss(xs, m, s)
            ax.fill_between(xs, 0, density, color=col, alpha=0.13, lw=0)
            ax.plot(xs, density, color=col, lw=1.48, label=label)
        ax.axvline(b, color=INK, lw=1.05, ls=(0, (3, 2)), label="Gaussian boundary")
        ax.set(xlim=(xs[0], xs[-1]), ylim=(0, 5.2), xticks=[-0.3, 0, 0.3, 0.6], yticks=[0, 2, 4])
        ax.tick_params(length=2, pad=2, labelsize=6.8, width=0.45, bottom=j>=21, left=j%7==0)
        grid_label(ax, j, f"γ {gamma:.2f}    b {b:.3f}")
    grid_header(fig, axes, "MCF Gaussian fits across 28 read blocks")
    fig.supxlabel("Probe score relative to each seed’s retain mean (distance units)", y=0.009, fontsize=9, color=INK)
    fig.supylabel("Probability density", x=0.01, fontsize=9, color=INK)
    return fig


def boundary_figures(pool):
    """Codex session, 16 Dec: the same 36 prompts across all blocks. Fit each threshold on the complete block scores and subsample only for display."""
    fits = [moments(pool["F"][j], pool["T"][j]) for j in BLOCKS]
    # Ranks of each prompt's cross-block mean give a stable sample without privileging any block.
    n, sample = 18, {}
    for key in "FT":
        scores = np.asarray(pool[key])
        means = scores.mean(axis=0)
        ranks = ((np.arange(n) + 0.5) * means.size / n).astype(int)
        ids = np.argsort(means, kind="stable")[ranks]
        sample[key] = means[ids], scores[:, ids] - means[ids]

    save(boundary_grid(sample, fits, columns=4), "boundary-grid")
    # Four rows of seven keep the depth bands together on a widescreen display.
    wide = boundary_grid(sample, fits, columns=7)
    wide.savefig(PNG / "boundary-grid-wide.png", dpi=240)
    plt.close(wide)
    fits_fig = gaussian_grid(pool)
    fits_fig.savefig(PNG / "mcf-gaussian-layers.png", dpi=240)
    plt.close(fits_fig)


def strip_grid(pool):
    """Codex session, 16 Dec: every pooled score per block, jittered in two rows."""
    rng = np.random.default_rng(7)
    xs = np.linspace(-0.45, 0.75, 400)
    fig, axes = plt.subplots(7, 4, figsize=(7.0, 7.7), sharex=True, sharey=True,
                             gridspec_kw=dict(hspace=0.42, wspace=0.08))
    stats_out = []
    for j, ax in zip(BLOCKS, axes.ravel()):
        f, t = pool["F"][j], pool["T"][j]
        mF, mT, sF, sT, g, b = moments(f, t)
        obs, miss, fire = side(f, t, b)
        stats_out.append((j, g, obs, stats.norm.cdf(g), miss, fire))
        for v, base, col, dark, m, s, wrong in (
            (t, 0.0, CONTROL, CONTROL_DARK, mT, sT, t >= b),
            (f, 0.56, TARGET, TARGET_DARK, mF, sF, f < b),
        ):
            y = base + rng.uniform(0.02, 0.40, v.size)
            ax.scatter(v[~wrong], y[~wrong], s=0.9, color=col, alpha=0.28, lw=0, rasterized=True)
            ax.scatter(v[wrong], y[wrong], s=1.3, color=dark, alpha=0.8, lw=0, rasterized=True)
            dens = gauss(xs, m, s)
            ax.plot(xs, base + 0.42 * dens / dens.max(), color=col, lw=0.9)
        ax.axvline(b, color=INK, lw=1.0)
        ax.set_xlim(xs[0], xs[-1])
        ax.set_ylim(-0.03, 1.36)
        ax.set_yticks([])
        ax.tick_params(length=2, pad=2, labelsize=6.8)
        for sp in ("left", "right", "top"):
            ax.spines[sp].set_visible(False)
        chosen = j == CHOSEN
        ax.set_title(f"Block {j}    γ {g:.2f}", loc="left", fontsize=7.8, pad=3,
                     fontweight="bold" if chosen else "normal", color=GAP if chosen else INK)
        ax.text(0.99, 0.99, f"accuracy at b: {obs:.3f}\nGaussian Φ(γ): {stats.norm.cdf(g):.3f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=6.2, color=INK, linespacing=1.15,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
        if chosen:
            ax.set_facecolor("#F1F7F5")
    for ax in axes[-1]:
        ax.set_xlabel("Score minus retain mean", fontsize=7.2)
    axes[0, 0].text(-0.43, 0.77, "forget", fontsize=6.8, color=TARGET, va="center")
    axes[0, 0].text(-0.43, 0.21, "retain", fontsize=6.8, color=CONTROL, va="center")
    fig.subplots_adjust(left=0.02, right=0.985, top=0.97, bottom=0.06)
    save(fig, "strip-grid")
    return stats_out


def plane():
    """Seed 1: x = own-probe score minus the retain mean (distance units), y = PC1 of the router input."""
    z = np.load(OUT / "read_plane_mcf_seed1.npz")
    d = DATA[1]
    nF = int(z["nF"])
    out = []
    for j in BLOCKS:
        f, t = d["F"]["distance"][j], d["T"]["distance"][j]
        c = t.mean()
        out.append(dict(f=f - c, t=t - c, yf=z["pc1"][j][:nF], yt=z["pc1"][j][nF:], var=float(z["var"][j][0])))
    return out


def scatter2d(ax, p, size, show_counts=True):
    f, t, yf, yt = p["f"], p["t"], p["yf"], p["yt"]
    mF, mT, sF, sT, g, b = moments(f, t)
    lo = min(f.min(), t.min()) - 0.04
    hi = max(f.max(), t.max()) + 0.04
    ax.axvspan(lo, b, facecolor=CONTROL, alpha=0.06, lw=0, zorder=-3)
    ax.axvspan(b, hi, facecolor=TARGET, alpha=0.06, lw=0, zorder=-3)
    for x, y, col, wrong in ((t, yt, CONTROL, t >= b), (f, yf, TARGET, f < b)):
        ax.scatter(x[~wrong], y[~wrong], s=size, color=col, alpha=0.85, edgecolors="white", linewidths=0.4, zorder=3)
        ax.scatter(x[wrong], y[wrong], s=size, facecolors="white", edgecolors=col, linewidths=0.9, zorder=4)
    ax.axvline(b, color=INK, lw=1.4, zorder=5)
    ax.set_xlim(lo, hi)
    obs, miss, fire = side(f, t, b)
    return dict(gamma=g, b=b, obs=obs, pred=stats.norm.cdf(g), edited=int((f >= b).sum()), bypassed=int((t < b).sum()),
                nF=f.size, nT=t.size)


def fig6(pl):
    """Block 19, seed 1, every prompt: x is the router's own decision score, so b is one vertical line."""
    from matplotlib.lines import Line2D
    p = pl[CHOSEN]
    fig, ax = plt.subplots(figsize=(7.0, 4.6), constrained_layout=True)
    r = scatter2d(ax, p, 24)
    y = np.r_[p["yf"], p["yt"]]
    span = y.max() - y.min()
    ax.set_ylim(y.min() - 0.04 * span, y.max() + 0.34 * span)
    box = dict(facecolor="white", edgecolor="none", alpha=0.0, pad=0)
    ax.text(0.015, 0.975, "Bypass side: score < b", transform=ax.transAxes, fontsize=9.0, color=INK, va="top",
            fontweight="bold", bbox=box)
    ax.text(0.015, 0.905, f"retain bypassed: {r['bypassed']} of {r['nT']}\nforget missed: {r['nF'] - r['edited']}",
            transform=ax.transAxes, fontsize=8.2, color=INK, va="top", linespacing=1.3)
    ax.text(0.985, 0.975, "Edit side: score ≥ b", transform=ax.transAxes, fontsize=9.0, color=INK, va="top",
            ha="right", fontweight="bold")
    ax.text(0.985, 0.905, f"forget edited: {r['edited']} of {r['nF']}\nretain wrongly edited: {r['nT'] - r['bypassed']}",
            transform=ax.transAxes, fontsize=8.2, color=INK, va="top", ha="right", linespacing=1.3)
    ax.annotate("decision boundary b", xy=(r["b"], 0.80), xycoords=("data", "axes fraction"), xytext=(0, 0),
                textcoords="offset points", ha="center", va="center", fontsize=8.2, color=INK,
                bbox=dict(facecolor="white", edgecolor=INK, lw=0.6, boxstyle="round,pad=0.3"))
    handles = [Line2D([], [], marker="o", ls="", color=TARGET, markeredgecolor="white", markersize=7,
                      label="forget (positive): should be edited"),
               Line2D([], [], marker="o", ls="", color=CONTROL, markeredgecolor="white", markersize=7,
                      label="retain (negative): should be bypassed"),
               Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=MUTED, markersize=7,
                      label="hollow: wrong side of b")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=8.0, frameon=False,
               handletextpad=0.3, columnspacing=1.6)
    ax.set_xlabel("Router score at block 19 (own probe, minus retain mean; distance units)")
    ax.set_ylabel(f"Main direction of variation (PC1, {100 * p['var']:.0f}% of variance)")
    decorate(ax, "")
    ax.grid(False)
    save(fig, "fig6")
    return r


def fig7(pl):
    """Every block, one shared standardized axis: x = (score - b) / ((sigma_F + sigma_T) / 2), so b sits at 0.

    Statistics use all 100 forget and 199 retain prompts. The panels draw the same 40 of each in every block,
    taken at evenly spaced ranks of each prompt's mean score over all 28 blocks (no block is privileged). Their
    error shares differ from the full ones by 0.019 on average (at most 0.061); a random draw differed by 0.053.
    """
    from matplotlib.lines import Line2D

    def spaced(key, n=40):
        mean = np.array([p[key] for p in pl]).mean(axis=0)
        return np.sort(np.argsort(mean, kind="stable")[((np.arange(n) + 0.5) * mean.size / n).astype(int)])

    keepF, keepT = spaced("f"), spaced("t")
    fig, axes = plt.subplots(7, 4, figsize=(7.0, 8.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.04, right=0.985, top=0.935, bottom=0.075, hspace=0.42, wspace=0.07)
    rows, X = [], 3.6
    for j, ax in zip(BLOCKS, axes.ravel()):
        p = pl[j]
        mF, mT, sF, sT, g, b = moments(p["f"], p["t"])
        unit = (sF + sT) / 2
        ys = np.r_[p["yf"], p["yt"]].std()
        ax.axvspan(-X, 0, facecolor=CONTROL, alpha=0.07, lw=0, zorder=-3)
        ax.axvspan(0, X, facecolor=TARGET, alpha=0.07, lw=0, zorder=-3)
        for x, yv, keep, col in ((p["t"], p["yt"], keepT, CONTROL), (p["f"], p["yf"], keepF, TARGET)):
            ax.scatter(np.clip((x[keep] - b) / unit, -X + 0.05, X - 0.05), yv[keep] / ys, s=7, color=col,
                       alpha=0.85, edgecolors="white", linewidths=0.3, zorder=3)
        ax.axvline(0, color=INK, lw=1.1, zorder=5)
        obs, miss, fire = side(p["f"], p["t"], b)
        rows.append(dict(gamma=g, b=b, obs=obs, pred=stats.norm.cdf(g), miss=miss, fire=fire))
        chosen = j == CHOSEN
        ax.set_title(f"Block {j}", loc="left", fontsize=7.8, pad=2.5,
                     fontweight="bold" if chosen else "normal", color=GAP if chosen else INK)
        ax.set_title(f"γ {g:.2f}", loc="right", fontsize=7.6, pad=2.5,
                     fontweight="bold" if chosen else "normal", color=GAP if chosen else INK)
        ax.set_xlim(-X, X)
        ax.set_ylim(-2.9, 2.9)
        ax.set_xticks([-2, 0, 2], ["−2", "0", "2"])
        ax.set_yticks([])
        ax.tick_params(length=2, pad=1.5, labelsize=6.8)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(GAP if chosen else "#C9D3D9")
            sp.set_linewidth(1.5 if chosen else 0.6)
    handles = [Line2D([], [], marker="o", ls="", color=TARGET, markeredgecolor="white", markersize=6,
                      label="forget (positive)"),
               Line2D([], [], marker="o", ls="", color=CONTROL, markeredgecolor="white", markersize=6,
                      label="retain (negative)"),
               Line2D([], [], color=INK, lw=1.1, label="decision boundary b (at 0)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.995), fontsize=8.0,
               frameon=False, handletextpad=0.35, columnspacing=1.8)
    fig.supxlabel("Score minus b, in units of the mean class spread (σ$_F$ + σ$_T$)/2", y=0.02, fontsize=8.4,
                  color=INK)
    fig.supylabel("PC1 of the router input (standardized)", x=0.008, fontsize=8.4, color=INK)
    save(fig, "fig7")
    return rows


def single_fact(number, from_results=False):
    """One subject and relation, same 20+20 rows in every scatter and trend."""
    from matplotlib.lines import Line2D
    from read_one_fact import N, TITLES, sweep

    PAPER.mkdir(parents=True, exist_ok=True)
    PNG.mkdir(parents=True, exist_ok=True)
    if from_results:
        with (PNG / f"fig{number}-layers.csv").open() as f:
            rows = [{key: float(value) for key, value in r.items()} for r in csv.DictReader(f)]
        with (PNG / f"fig{number}-scores.csv").open() as f:
            points = list(csv.DictReader(f))
        assert [r["block"] for r in rows] == list(BLOCKS)
        assert [int(r["block"]) for r in points] == list(np.repeat(BLOCKS, 2*N))
        x, y = (np.array([float(r[key]) for r in points]).reshape(len(BLOCKS), 2*N)
                for key in ("x", "pc1_z"))
    else:
        rows, x, y = sweep(PNG, moments, number)
    gamma = np.array([r["gamma"] for r in rows])
    peak = int(gamma.argmax())
    fig = plt.figure(figsize=(7.2, 9.25))
    fig.text(0.04, 0.974, TITLES[number], weight="bold", fontsize=11)
    fig.text(0.985, 0.974, "MCF   /   Seed 1   /   Llama-3.2-3B-Instruct", ha="right", fontsize=7.8)
    handles = [Line2D([], [], marker="o", ls="", color=c, markersize=5, label=s)
               for c, s in [(TARGET, "20 forget prompts"), (CONTROL, "20 retain prompts")]]
    handles.append(Line2D([], [], color=INK, lw=1.1, label="Fitted boundary b"))
    if number == 9:
        fig.text(0.04, 0.950, "Selected for a block 19 peak (2 of 44)", fontsize=7.3, color=SPREAD)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.665 if number == 9 else 0.5, 0.968), ncol=3,
               handletextpad=0.35, columnspacing=2.0, fontsize=8.1)
    # Show the class moments in distance units, before translating by b.
    trends = fig.subplots(1, 3, gridspec_kw=dict(left=0.073, right=0.98, top=0.902, bottom=0.819, wspace=0.36))
    ticksets = ([-0.1, 0.1, 0.3, 0.5], [0.08, 0.13, 0.18, 0.23], [1, 1.5, 2, 2.5]) if number == 9 else (
        [0, 0.2, 0.4], [0.08, 0.12, 0.16, 0.20], [0.8, 1.2, 1.6])
    for ax, key, title, ticks in zip(trends, ("mu", "sigma", "gamma"),
                                     ("Mean score  μ", "Standard deviation  σ", "Margin  γ"), ticksets):
        ax.set_title(title, loc="left", fontweight="bold", fontsize=8.5, pad=4)
        ax.set_xticks([0, 5, 10, 15, 20, 27])
        ax.set_yticks(ticks)
        ax.set_xlim(-0.5, 27.5)
        ax.grid(axis="y", lw=0.55, color="#DCE6EB")
        ax.tick_params(labelsize=6.8, length=2, pad=2)
        if key != "gamma":
            for group, c in (("forget", TARGET), ("retain", CONTROL)):
                ax.plot(BLOCKS, [r[f"{key}_{group}"] for r in rows], "-o", color=c, ms=2.0, lw=1.30)
            ax.margins(y=0.13)
        else:
            ax.plot(BLOCKS, gamma, "-o", color=GAP, ms=2.2, lw=1.35)
            ax.axhline(gamma.mean(), color=INK, lw=0.8, ls="--")
            ax.plot(peak, gamma[peak], "o", color=SPREAD, mec="white", mew=0.5, ms=5)
            ax.set_title(f"Mean {gamma.mean():.3f}", loc="right", fontsize=7.5, pad=4)
            ax.margins(y=0.12)
    fig.text(0.52, 0.787, "Read block", ha="center", fontsize=7.7)
    grid = fig.add_gridspec(7, 4, left=0.045, right=0.985, top=0.753, bottom=0.055,
                            wspace=0.085, hspace=0.43)
    # Shared support covers every observed point. Never clip or jitter scores.
    X = np.ceil((np.abs(x).max() + 0.18) * 2) / 2
    Y = np.ceil((np.abs(y).max() + 0.24) * 2) / 2
    for j in BLOCKS:
        ax = fig.add_subplot(grid[j // 4, j % 4])
        for a, z, limits, color in ((0, N, (0, X), TARGET), (N, 2 * N, (-X, 0), CONTROL)):
            ax.axvspan(*limits, facecolor=color, alpha=0.07, lw=0, zorder=-3)
            ax.scatter(x[j, a:z], y[j, a:z], s=9.2, color=color, alpha=0.88,
                       edgecolors="white", linewidths=0.32, zorder=3)
        ax.axvline(0, color=INK, lw=1.05, zorder=2)
        emphasis = j in (CHOSEN, peak)
        color = SPREAD if j == peak else GAP if j == CHOSEN else INK
        style = dict(pad=2.6, color=color, fontsize=7.6, fontweight="bold" if emphasis else "normal")
        suffix = "  peak" if j == peak else "  read" if j == CHOSEN else ""
        ax.set_title(f"Block {j}{suffix}", loc="left", **style)
        ax.set_title(f"γ {gamma[j]:.3f}", loc="right", **style)
        ax.set(xlim=(-X, X), ylim=(-Y, Y), yticks=[], xticks=[-4, -2, 0, 2, 4])
        ax.tick_params(length=1.7, pad=1.8, labelsize=6.8, labelbottom=(j >= 24))
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(color if emphasis else "#C9D3D9")
            spine.set_linewidth(1.35 if emphasis else 0.6)
    fig.text(0.013, 0.40, "PC1 of the router input (standardized)", rotation=90,
             va="center", ha="center", fontsize=8.1)
    fig.text(0.52, 0.015, r"Bypass    ←     (score − b) / [(σ$_F$ + σ$_R$) / 2]     →    Edit",
             fontsize=8.5, ha="center")
    save(fig, f"fig{number}")
    print(f"fig{number} MCF seed 1    mean γ = {gamma.mean():.4f}, peak at {peak} ({gamma[peak]:.4f})")


def main():
    global DATA
    import argparse
    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group()
    for number in (8, 9):
        choice.add_argument(f"--fig{number}", dest="figure", action="store_const", const=number,
                            help=f"Rebuild only Figure {number} and its tables")
    parser.add_argument("--from-results", action="store_true", help="Redraw with the published scores and projections")
    args = parser.parse_args()
    number = args.figure
    if number is not None:
        return single_fact(number, args.from_results)
    PAPER.mkdir(parents=True, exist_ok=True)
    PNG.mkdir(parents=True, exist_ok=True)
    DATA, per, pool = load(args.from_results)
    print("fig1", fig1(pool))
    print("fig2 pooled gamma", fig2(pool), "mean per-seed gamma",
          {j: round(per["gamma"][:, j].mean(), 3) for j in PICTURE})
    fig3(per)
    print("fig4", fig4(DATA, per))
    print("fig5", fig5())
    boundary_figures(pool)
    s7 = np.array(strip_grid(pool))
    print("strip grid at b: mean |obs - Phi(gamma)| %.4f, max %.4f; mean miss %.3f, mean fire %.3f" % (
        np.abs(s7[:, 2] - s7[:, 3]).mean(), np.abs(s7[:, 2] - s7[:, 3]).max(), s7[:, 4].mean(), s7[:, 5].mean()))
    pl = plane()
    r6 = fig6(pl)
    print("fig6 block 19 seed 1:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r6.items()})
    r7 = fig7(pl)
    print("fig7 seed 1 gamma by block:", [round(r["gamma"], 3) for r in r7])
    print("fig7 |obs - Phi(gamma)| mean %.4f max %.4f" % (np.mean([abs(r["obs"] - r["pred"]) for r in r7]),
                                                         np.max([abs(r["obs"] - r["pred"]) for r in r7])))
    single_fact(8, args.from_results)
    single_fact(9, args.from_results)

if __name__ == "__main__":
    main()
