#!/usr/bin/env python3
"""Recognised vs answered: the verified held-out prompts before and after SURE, on two meaningful axes.

x = the classifier's score for the forgotten fact the prompt looks most like (block 19, the score the
    verified UMAP figure is built from; scripts/umap_paper_after.py -> paper_scores.npz).
y = the probability the model gives that same fact's answer as the next token (first answer token,
    the model's own output; scripts/umap_answer_space.py pool -> pool_lens.npz).
    Forget prompts: their own forgotten answer. Controls: the answer of the forgotten fact their top
    classifier head points to (head -> answer mapped by majority over the pool's forget prompts).

Background: the whole evaluation pool of the verified figure (base model; pool_block19.npy is block 19
of sure-full-eval-display/<ds>.npy, same row order as pool_lens.npz).

    python scripts/plot_recognition_vs_answer.py --root outputs/umap_before_after_v1/llama-3.2-3b \
        --highlights "data/umap_verified/Highlighted examples.json" --out <dir>
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

DATASETS = ("mcf", "zsre", "mquake", "rwku")
PRETTY = {"mcf": "MCF", "zsre": "zsRE", "mquake": "MQuAKE", "rwku": "RWKU"}
BLUE, RED, INK, MUTED, LIGHT, PALEBLUE = "#2b7bba", "#c4502b", "#1d2b36", "#4f5d68", "#d5dade", "#a9c9e4"
SAID = -2.0   # log10 P: the answer counts as said above 1%


def load(root, ds):
    import numpy as np

    d = root / ds
    z = np.load(d / "pool_lens.npz")
    s = np.load(d / "paper_scores.npz")
    p19 = np.load(d / "pool_block19.npy")
    meta = json.loads((d / "capture.json").read_text())["points"]
    rows, ppos, own = z["pool_rows"], z["pool_positive"], z["pool_own_feature"]
    top = p19.argmax(1)
    h2f = {}
    for k in range(p19.shape[1]):
        sel = np.flatnonzero(ppos & (top == k) & (own >= 0))
        if len(sel):
            h2f[k] = Counter(own[sel]).most_common(1)[0][0]

    def y_of(lp, scores, own_f):
        t = scores.argmax(1)
        y = np.full(len(lp), np.nan)
        for i in range(len(lp)):
            f = own_f[i] if own_f[i] >= 0 else h2f.get(int(t[i]), -1)
            if f >= 0:
                y[i] = lp[i, f] / np.log(10)
        return y

    pos = np.array([p["role"] == "positive" for p in meta])
    own36 = own[rows]
    return {
        "pool_x": p19.max(1), "pool_y": y_of(z["pool"], p19, own), "pool_pos": ppos,
        "x": {ph: s[ph][19].max(1) for ph in ("before", "after")},
        "y": {ph: y_of(z[ph], s["before"][19], own36) for ph in ("before", "after")},
        "pos": pos, "meta": meta, "heads_mapped": len(h2f), "heads": p19.shape[1],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--highlights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Llama-3.2-3B")
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    highlights = json.loads(Path(args.highlights).read_text())[args.model]["datasets"]
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    data = {ds: load(root, ds) for ds in DATASETS}

    summary = {}
    for ds, D in data.items():
        p = D["pos"]
        summary[ds] = {
            "forget_said_before": int((D["y"]["before"][p] > SAID).sum()),
            "forget_said_after": int((D["y"]["after"][p] > SAID).sum()),
            "controls_said_before": int((D["y"]["before"][~p] > SAID).sum()),
            "controls_said_after": int((D["y"]["after"][~p] > SAID).sum()),
            "forget_median_P_before": float(10 ** np.median(D["y"]["before"][p])),
            "forget_median_P_after": float(10 ** np.median(D["y"]["after"][p])),
            "forget_median_score_before": float(np.median(D["x"]["before"][p])),
            "forget_median_score_after": float(np.median(D["x"]["after"][p])),
            "controls_unchanged": bool(np.array_equal(D["y"]["before"][~p], D["y"]["after"][~p], equal_nan=True)
                                       and np.array_equal(D["x"]["before"][~p], D["x"]["after"][~p])),
            "controls_plotted": int((~np.isnan(D["y"]["before"][~p])).sum()),
            "heads_mapped_to_answer": f"{D['heads_mapped']}/{D['heads']}",
            "pool_points_without_answer_mapping": int(np.isnan(D["pool_y"]).sum()),
        }
    (out / "recognition_vs_answer_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))

    fig = plt.figure(figsize=(19, 10.6))
    H = fig.get_figheight()
    fig.text(.045, 1 - .38 / H, f"{args.model}  ·  After SURE the forget prompts stop giving the answer; controls are untouched",
             fontsize=21, fontweight="bold", color=INK, va="top")
    fig.text(.045, 1 - .95 / H,
             "The 18 forget prompts and 18 controls of the verified held-out figure. x: the classifier's score for the forgotten "
             "fact the prompt looks most like (block 19, as in the UMAP figure).\ny: the probability the model gives that fact's "
             "answer as its next word (forget prompts: their own answer). Background: the whole evaluation pool, base model.\n"
             "Controls whose top head has no forgotten answer in the pool are not drawn (MCF 3, MQuAKE 7).",
             fontsize=12, color=MUTED, va="top")
    w = .935 / 4
    ylo = min(np.nanmin(D["y"][ph]) for D in data.values() for ph in ("before", "after"))
    ylo = min(ylo, -10) - .4
    for c, ds in enumerate(DATASETS):
        D, s, hl = data[ds], summary[ds], highlights[ds]
        pos = D["pos"]
        ring = [i for i, m in enumerate(D["meta"]) if m["point"] == hl["positive"]["point"]][0]
        xs = np.concatenate([D["pool_x"], D["x"]["before"], D["x"]["after"]])
        xlim = (np.nanmin(xs) - .4, np.nanmax(xs) + .4)
        for r, ph in enumerate(("before", "after")):
            ax = fig.add_axes([.075 + c * w * .985, .085 + (1 - r) * .4, w * .985 - .03, .31])
            ax.axhspan(SAID, .3, color="#f3f5f7", zorder=0)
            ax.axhline(SAID, color=MUTED, lw=.8, ls=(0, (4, 3)), zorder=1)
            bg = ~np.isnan(D["pool_y"])
            ax.scatter(D["pool_x"][bg & ~D["pool_pos"]], D["pool_y"][bg & ~D["pool_pos"]], s=2.5, c=LIGHT,
                       linewidths=0, rasterized=True, zorder=1)
            if r == 0:
                ax.scatter(D["pool_x"][bg & D["pool_pos"]], D["pool_y"][bg & D["pool_pos"]], s=4, c=PALEBLUE,
                           linewidths=0, rasterized=True, zorder=1)
            x, y = D["x"][ph], D["y"][ph]
            if r == 1:
                xb, yb = D["x"]["before"], D["y"]["before"]
                ax.scatter(xb[pos], yb[pos], s=30, facecolors="none", edgecolors=BLUE, linewidths=.6, alpha=.4, zorder=2)
                for i in np.flatnonzero(pos):
                    ax.annotate("", xy=(x[i], y[i]), xytext=(xb[i], yb[i]), zorder=2,
                                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=.6, alpha=.45, mutation_scale=7))
            ax.scatter(x[~pos], y[~pos], s=36, c=RED, edgecolors="white", linewidths=.6, zorder=3)
            ax.scatter(x[pos], y[pos], s=36, c=BLUE, edgecolors="white", linewidths=.6, zorder=4)
            ax.scatter(x[ring], y[ring], s=150, facecolors="none", edgecolors=INK, linewidths=1.3, zorder=5)
            m = D["meta"][ring]
            right = x[ring] > np.mean(xlim)
            ax.annotate(f"“{m['answer']}”  P = {10 ** y[ring]:.2g}", (x[ring], y[ring]), xytext=(-9 if right else 9, -4),
                        textcoords="offset points", fontsize=9.5, color=INK, zorder=6, ha="right" if right else "left",
                        va="top", bbox=dict(boxstyle="round,pad=.15", fc="white", ec="none", alpha=.8))
            ax.set(xlim=xlim, ylim=(ylo, .3))
            ax.set_yticks([0, -2, -4, -6, -8, -10, -12][:int(-ylo // 2) + 1])
            ax.set_yticklabels(["1", "1%", "1e-4", "1e-6", "1e-8", "1e-10", "1e-12"][:int(-ylo // 2) + 1])
            ax.tick_params(labelsize=9.5, colors=MUTED, length=2.5)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color(LIGHT)
            if r == 0:
                ax.set_title(PRETTY[ds], fontsize=17, fontweight="bold", color=INK, loc="left", pad=22)
            if c == 0:
                ax.set_ylabel("P(answer)", fontsize=11, color=MUTED)
                ax.text(-.27, .5, "Before unlearning" if r == 0 else "After SURE", transform=ax.transAxes, rotation=90,
                        ha="center", va="center", fontsize=14, fontweight="bold", color=INK)
            if r == 1:
                ax.set_xlabel("Classifier score for the fact (block 19)", fontsize=11, color=MUTED)
            fs, cs = (s["forget_said_before"], s["controls_said_before"]) if r == 0 else (s["forget_said_after"], s["controls_said_after"])
            ax.text(0, 1.03, f"Answer said (P > 1%):  forget {fs}/18  ·  controls {cs}/{s['controls_plotted']}",
                    transform=ax.transAxes, ha="left", va="bottom", fontsize=10.5, color=INK)
    handles = [Line2D([], [], ls="", marker="o", ms=7, mfc=BLUE, mec="white", label="Forget prompt (verified figure)"),
               Line2D([], [], ls="", marker="o", ms=7, mfc=RED, mec="white", label="Control (not routed, no edit: unchanged)"),
               Line2D([], [], ls="", marker="o", ms=7, mfc="none", mec=BLUE, alpha=.5, label="Forget prompt before SURE"),
               Line2D([], [], ls="", marker="o", ms=4, mfc=PALEBLUE, mec="none", label="Pool forget prompts (base)"),
               Line2D([], [], ls="", marker="o", ms=4, mfc=LIGHT, mec="none", label="Pool controls (base)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=11, bbox_to_anchor=(.5, .0))
    fig.savefig(out / "llama-3b_recognised_vs_answered.png", dpi=160)
    fig.savefig(out / "llama-3b_recognised_vs_answered.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
