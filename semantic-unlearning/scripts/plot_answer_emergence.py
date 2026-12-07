#!/usr/bin/env python3
"""Where the forgotten answer appears inside the model, before and after SURE.

For the 18 forget prompts of the verified held-out figure: the probability of the prompt's own
answer (first token) read from every block through the model's own final norm and output layer
(logit lens; scripts/umap_answer_space.py lens -> answer_lens.npz). At block 27 this is the real
next-token probability. Base model vs SURE (Δe written after block 16).

    python scripts/plot_answer_emergence.py --root outputs/umap_before_after_v1/llama-3.2-3b \
        --highlights "data/umap_verified/Highlighted examples.json" --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DATASETS = ("mcf", "zsre", "mquake", "rwku")
PRETTY = {"mcf": "MCF", "zsre": "zsRE", "mquake": "MQuAKE", "rwku": "RWKU"}
BASE, SURE, INK, MUTED, LIGHT = "#2b7bba", "#c4502b", "#1d2b36", "#4f5d68", "#d5dade"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--highlights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Llama-3.2-3B")
    ap.add_argument("--write-block", type=int, default=16)
    ap.add_argument("--read-block", type=int, default=19)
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

    curves, summary = {}, {}
    for ds in DATASETS:
        z = np.load(root / ds / "answer_lens.npz")
        meta = json.loads((root / ds / "capture.json").read_text())["points"]
        rows, own = z["positive_rows"], z["own_feature"]
        cur = {ph: np.stack([z[ph][:, r, own[k]] for k, r in enumerate(rows)], 1) / np.log(10) for ph in ("before", "after")}
        # rank-1 check: is the answer the model's top guess at the last block?
        top1 = {ph: np.array([z[f"top1_{ph}"][-1, r] == z["feature_token_ids"][own[k]] for k, r in enumerate(rows)])
                for ph in ("before", "after")}
        hl = highlights[ds]["positive"]["point"]
        k_hl = [k for k, r in enumerate(rows) if meta[r]["point"] == hl][0]
        curves[ds] = (cur, k_hl, meta[rows[k_hl]]["answer"])
        b, a = cur["before"], cur["after"]
        summary[ds] = {
            "median_P_block27_before": float(10 ** np.median(b[-1])), "median_P_block27_after": float(10 ** np.median(a[-1])),
            "peak_block_median_before": int(np.argmax(np.median(b, 1))),
            "answer_is_top1_at_output_before": int(top1["before"].sum()), "answer_is_top1_at_output_after": int(top1["after"].sum()),
            "identical_through_block": int(np.flatnonzero(np.abs(a - b).max(1) > 0)[0] - 1),
            "max_P_any_block_after_median": float(10 ** np.median(a.max(0))),
        }
    (out / "answer_emergence_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))

    fig, axes = plt.subplots(1, 4, figsize=(19, 6.4), sharey=True)
    fig.subplots_adjust(left=.06, right=.985, top=.68, bottom=.2, wspace=.08)
    fig.text(.06, .965, f"{args.model}  ·  Where the forgotten answer appears inside the model, before and after SURE",
             fontsize=20, fontweight="bold", color=INK, va="top")
    fig.text(.06, .885,
             "The 18 forget prompts of the verified held-out figure. At every block the hidden state is read through the model's own "
             "output layer (logit lens):\nhow likely is the model to say the prompt's answer at that point?  Block 27 is the real "
             "output. Lines: median, band: middle 50%, thin line: the example below each panel.",
             fontsize=12, color=MUTED, va="top")
    L = None
    for c, ds in enumerate(DATASETS):
        ax = axes[c]
        (cur, k_hl, ans) = curves[ds]
        L = cur["before"].shape[0]
        x = np.arange(L)
        ax.axvspan(args.write_block - .5, L - .5, color="#f6f7f8", zorder=0)
        ax.axvline(args.write_block - .5, color=MUTED, lw=.9, ls=(0, (4, 3)), zorder=1)
        for ph, col in (("after", SURE), ("before", BASE)):
            y = cur[ph]
            q1, med, q3 = np.percentile(y, [25, 50, 75], axis=1)
            ax.fill_between(x, q1, q3, color=col, alpha=.15, lw=0, zorder=2)
            ax.plot(x, med, color=col, lw=2.2, zorder=4)
            ax.plot(x, y[:, k_hl], color=col, lw=.9, ls=(0, (2, 1.5)), alpha=.9, zorder=3)
        s = summary[ds]
        ax.set_title(PRETTY[ds], fontsize=17, fontweight="bold", color=INK, loc="left", pad=26)
        ax.text(0, 1.03, f"P(answer) at the output, median: {s['median_P_block27_before']:.2g} → {s['median_P_block27_after']:.1g}",
                transform=ax.transAxes, fontsize=10.5, color=INK, va="bottom")
        ax.text(args.write_block - .1, -11.6, "SURE edit added\nto block 16's output", fontsize=9, color=MUTED, va="bottom")
        ax.text(.02, -.17, f"thin line: “{ans}”  {10 ** cur['before'][-1, k_hl]:.2g} → {10 ** cur['after'][-1, k_hl]:.1g}",
                transform=ax.transAxes, fontsize=10, color=INK, va="top")
        ax.set_xlim(-.5, L - .5)
        ax.set_xticks([0, 4, 8, 12, 16, 20, 24, 27])
        ax.set_xlabel("Block", fontsize=11, color=MUTED)
        ax.tick_params(labelsize=10, colors=MUTED, length=2.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(LIGHT)
    lo = min(np.percentile(curves[ds][0][ph], 25, axis=1).min() for ds in DATASETS for ph in ("before", "after"))
    lo = min(lo, min(curves[ds][0][ph][:, curves[ds][1]].min() for ds in DATASETS for ph in ("before", "after")))
    lo = max(np.floor(lo), -12.0) - .2   # block 0 of the logit lens is meaningless and very low
    ticks = list(range(0, int(lo) - 1, -2))
    axes[0].set_ylim(lo, .2)
    axes[0].set_yticks(ticks)
    axes[0].set_yticklabels(["1" if t == 0 else "1%" if t == -2 else f"1e{t}" for t in ticks])
    axes[0].set_ylabel("P(answer) read at this block", fontsize=11.5, color=INK)
    handles = [Line2D([], [], color=BASE, lw=2.2, label="Before unlearning (base model)"),
               Line2D([], [], color=SURE, lw=2.2, label="After SURE"),
               Line2D([], [], color=MUTED, lw=.9, ls=(0, (4, 3)), label="SURE adds Δe to block 16's output: blocks 0–15 identical (lines overlap)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=11.5, bbox_to_anchor=(.5, .0))
    fig.savefig(out / "llama-3b_answer_emergence.png", dpi=160)
    fig.savefig(out / "llama-3b_answer_emergence.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
