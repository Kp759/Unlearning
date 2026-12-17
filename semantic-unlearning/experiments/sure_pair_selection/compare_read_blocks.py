"""MCF companion to Figure 6. Run from the repository root with Python 3.11."""
import csv
from pathlib import Path

import numpy as np

import read_story as story
from read_story import CONTROL, TARGET, INK, GAP, SEEDS, plt

PAIR = (19, 20)
STEM = "mcf-read-19-vs-20"
SUB = "#465F70"


def compare(data, pool):
    """Match Figure 4's paired subject draws, keeping the five banks fixed."""
    rng = np.random.default_rng(20261216)
    draws = []
    for seed in SEEDS:
        bank = data[seed]
        n = bank["subjects"]
        weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), 2000)])
        gamma = story.D.metrics(bank, "distance", weights)["gamma"][:, PAIR]
        rates = []
        for key in ("F", "T"):
            # The original sign carries the calibrated decision. Never recenter here.
            z = bank[key]["distance"][list(PAIR)]
            w = weights[:, bank[key + "_group"]]
            hits = z >= 0 if key == "F" else z < 0
            rates.append((w @ hits.T) / w.sum(1, keepdims=True))
        draws.append(np.stack([gamma, *rates]))
    means = np.mean(draws, axis=0)
    changes = means[:, :, 1] - means[:, :, 0]
    for label, diff in zip(("gamma", "forget edit", "retain bypass"), changes):
        print(f"Block 20 minus 19, {label}: {diff[0]:.6f}, paired 95% range",
              np.quantile(diff[1:], [0.025, 0.975]).round(6))
    with (story.OUT / "read_theory.csv").open() as f:
        prior = {(int(r["seed"]), int(r["R"])): r for r in csv.DictReader(f)}
    rows = []
    for i, block in enumerate(PAIR):
        for s, draws_s in zip(SEEDS, draws):
            g, edit, bypass = draws_s[:, 0, i]
            np.testing.assert_allclose([g, min(edit, bypass)],
                                       [float(prior[s, block][k]) for k in ("gamma", "obs_0")])
        f, t = pool["F"][block], pool["T"][block]
        mf, mt, sf, st, gamma, b = story.moments(f, t)
        f_ok, t_ok = int((f >= b).sum()), int((t < b).sum())
        rows.append(dict(block=block, mf=mf, mt=mt, sf=sf, st=st, gap=mf-mt, spread=sf+st,
                         gamma=gamma, b=b, f_ok=f_ok, t_ok=t_ok, nf=len(f), nt=len(t),
                         worst=min(f_ok/len(f), t_ok/len(t)), mean_gamma=means[0, 0, i],
                         edit=means[1, 0, i], bypass=means[2, 0, i]))
    return rows


def render(rows):
    fig = plt.figure(figsize=(11.7, 7.2))

    def text(x, y, title, size=10, color=INK, bold=False, align="left"):
        fig.text(x, y, title, ha=align, va="center", fontsize=size, color=color,
                 weight="bold" if bold else "normal")

    a, b = rows
    text(.04, .939, "MCF read blocks 19 and 20", 19, bold=True)
    text(.96, .937, "Llama-3.2-3B-Instruct, seeds 1–5", 11, SUB, align="right")
    text(.04, .875, "At block 20 the gap between means grows by "
         f"{b['gap']/a['gap']-1:.1%}, while the combined spread grows by "
         f"{b['spread']/a['spread']-1:.1%}.", 12)

    xs = np.linspace(-.415, .64, 650)
    for row, bottom in zip(rows, (.512, .182)):
        ax = fig.add_axes([.079, bottom, .395, .218])
        for cls, col, label in (("t", CONTROL, "Retain"), ("f", TARGET, "Forget")):
            density = story.gauss(xs, row["m"+cls], row["s"+cls])
            ax.fill_between(xs, 0, density, color=col, alpha=.12, lw=0)
            ax.plot(xs, density, lw=1.9, color=col, label=label)
        ax.axvline(row["b"], ymax=0.74, ls=(0, (3, 2)), lw=1.1, color=INK, label="Gaussian threshold")
        ax.set(xlim=(xs[0], xs[-1]), ylim=(0, 4.9), yticks=[0, 1, 2, 3, 4],
               xticks=[-.4, -.2, 0, .2, .4, .6], ylabel="Density")
        ax.tick_params(length=2.8, labelsize=8.6)
        ax.text(.014, .94, f"Block {row['block']}", transform=ax.transAxes, ha="left",
                va="top", color=INK, fontsize=11, weight="bold")
        ax.annotate("", (row["mf"], 3.89), (row["mt"], 3.89),
                    arrowprops=dict(arrowstyle="<->", color=GAP, lw=1.45, shrinkA=0, shrinkB=0))
        ax.text((row["mt"]+row["mf"])/2, 4.12, f"Gap {row['gap']:.4f}",
                color=GAP, ha="center", va="bottom", fontsize=9.5, weight="bold")
        if row is a:
            ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(.5, 1.065), fontsize=9.4,
                      handlelength=1.7, handletextpad=.55, columnspacing=1.7)
        else:
            ax.set_xlabel("Score relative to each seed’s retain mean (distance units)", labelpad=5)

    def line(y, label, left, right, header=False, bold=False, label_color=None):
        color = GAP if header else INK
        size = 11 if header else 10.2
        text(.528, y, label, size, label_color or color, header or bold)
        text(.833, y, left, size, color, header or bold, "right")
        text(.963, y, right, size, color, header or bold, "right")

    line(.789, "Pooled Gaussian fits", "Block 19", "Block 20", header=True)
    for i, (label, key) in enumerate([("Gap between means", "gap"), ("Sum of standard deviations", "spread"),
                                      ("Standardized margin γ", "gamma"), ("Fitted threshold b", "b")]):
        line(.726-i*.053, label, f"{a[key]:.4f}", f"{b[key]:.4f}", bold=key=="gamma")
    line(.514, "Forget edits at b", *(f"{r['f_ok']} / {r['nf']}" for r in rows), label_color=TARGET)
    line(.461, "Retain bypasses at b", *(f"{r['t_ok']} / {r['nt']}" for r in rows), label_color=CONTROL)
    line(.408, "Worst-class accuracy at b", *(f"{r['worst']:.2%}" for r in rows), bold=True)

    line(.301, "Fixed sigmoid cutoff 0.5", "Block 19", "Block 20", header=True)
    line(.238, "Forget prompts edited", *(f"{r['edit']:.1%}" for r in rows), label_color=TARGET)
    line(.185, "Retain prompts bypassed", *(f"{r['bypass']:.1%}" for r in rows), label_color=CONTROL)
    text(.04, .059, "The curves pool centered scores. The fixed-cutoff rates use the original calibrated decisions, averaged equally over five seeds.",
         9.2, SUB)
    return fig


def main():
    data, _, pool = story.load()
    rows = compare(data, pool)
    story.PNG.mkdir(exist_ok=True, parents=True)
    Path("output/pdf").mkdir(exist_ok=True, parents=True)
    with (story.PNG / f"{STEM}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig = render(rows)
    fig.savefig(story.PNG / f"{STEM}.png", dpi=200)
    fig.savefig(Path("output/pdf") / f"{STEM}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
