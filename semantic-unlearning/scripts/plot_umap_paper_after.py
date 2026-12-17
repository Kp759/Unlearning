#!/usr/bin/env python3
"""The verified held-out UMAP figure, before and after SURE, in the paper figure's layout.

Before = the published coordinates (Verified for paper/<model> - Coordinates and prompts.json).
After = the same map with the SURE model's scores placed by UMAP.transform
(scripts/umap_paper_after.py). Points SURE does not change keep their published coordinate.

    python scripts/plot_umap_paper_after.py --root outputs/umap_before_after_v1/llama-3.2-3b \
        --points "data/umap_verified/Llama-3.2-3B - Coordinates and prompts.json" \
        --highlights "data/umap_verified/Highlighted examples.json" --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from textwrap import fill

DATASETS = ("mcf", "zsre", "mquake", "rwku")
PRETTY = {"mcf": "MCF", "zsre": "zsRE", "mquake": "MQuAKE", "rwku": "RWKU"}
BLUE, RED, INK, MUTED, FRAME, LIGHT = "#2b7bba", "#c4502b", "#1d2b36", "#4f5d68", "#8a99a6", "#d5dade"


def limits(*xy):
    import numpy as np

    pts = np.concatenate(xy)
    lo, hi = pts.min(0), pts.max(0)
    pad = (hi - lo) * .08 + 1e-6
    return (lo[0] - pad[0], hi[0] + pad[0]), (lo[1] - pad[1], hi[1] + pad[1])


def panel(ax, xy, pos, *, size, ghost=None, arrows=False, rings=(), read=False):
    import numpy as np

    if ghost is not None:
        moved = np.flatnonzero(np.abs(ghost - xy).max(1) > 0)
        ax.scatter(*ghost[moved].T, s=size * .8, facecolors="none", edgecolors=BLUE, linewidths=.5, alpha=.35, zorder=1)
        if arrows:
            for i in moved:
                ax.annotate("", xy=xy[i], xytext=ghost[i], zorder=1,
                            arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=.6, alpha=.5, mutation_scale=7))
    ax.scatter(*xy[~pos].T, s=size, c=RED, edgecolors="white", linewidths=.4, zorder=2)
    ax.scatter(*xy[pos].T, s=size, c=BLUE, edgecolors="white", linewidths=.4, zorder=3)
    for i in rings:
        ax.scatter(*xy[i], s=size * 4.2, facecolors="none", edgecolors=INK, linewidths=1.3, zorder=4)
    ax.set(xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set_color(FRAME if read else LIGHT)
        s.set_linewidth(1.2 if read else .8)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--points", required=True)
    ap.add_argument("--highlights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Llama-3.2-3B")
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    from matplotlib import pyplot as plt

    verified = json.loads(Path(args.points).read_text())
    highlights = json.loads(Path(args.highlights).read_text())[args.model]["datasets"]
    read = int(verified["read_block"])
    n = int(verified["block_count"])
    cols = (n + 1) // 2
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans"})

    def draw(datasets, name):
        sec_h = 7.9
        fig = plt.figure(figsize=(19, 1.9 + sec_h * len(datasets)))
        H = fig.get_figheight()
        fig.text(.02, 1 - .45 / H, f"{args.model}  ·  Held-out routing examples, before and after SURE unlearning",
                 fontsize=22, fontweight="bold", color=INK, va="top")
        fig.text(.02, 1 - 1.05 / H,
                 f"The 18 positive and 18 negative prompts of the verified figure, in the same UMAP. Before: the published "
                 f"coordinates. After: the SURE model (Δe written after block 16) placed in the same map.\n"
                 "Faint rings and arrows show where a positive was before. Negatives are not routed, receive no edit and stay "
                 "exactly in place. Black rings mark the examples printed below each dataset.",
                 fontsize=12, color=MUTED, va="top")
        for k, ds in enumerate(datasets):
            meta = json.loads((root / ds / "capture.json").read_text())
            xy = np.load(root / ds / "paper_xy.npz")
            pub, aft = xy["published"], xy["after"]
            pts = verified["datasets"][ds]["points"]
            pos = np.array([q["role"] == "positive" for q in pts])
            hl = highlights[ds]
            rings = [i for i, q in enumerate(pts) if q["point"] in (hl["positive"]["point"], hl["negative"]["point"])]
            top = 1 - (1.65 + sec_h * k) / H
            fig.add_artist(plt.Line2D([.02, .985], [top + .1 / H] * 2, color=LIGHT, lw=1.2))
            fig.text(.02, top - .05 / H, PRETTY[ds], fontsize=20, fontweight="bold", color=INK, va="top")
            fig.text(.02, top - .45 / H, f"Read block {read}", fontsize=12.5, color=MUTED, va="top")
            for r, (label, cur, ghost) in enumerate((("Before unlearning", pub, None), ("After SURE", aft, pub))):
                y0 = top - (1.0 + r * 2.35) / H
                big = fig.add_axes([.035, y0 - 2.0 / H, .105, 2.0 / H])
                xl, yl = limits(pub[read], aft[read])
                panel(big, cur[read], pos, size=26, ghost=ghost if ghost is None else ghost[read], arrows=True,
                      rings=rings, read=True)
                big.set(xlim=xl, ylim=yl)
                big.set_title(label, fontsize=11.5, color=INK, loc="left", fontweight="bold")
                for layer in range(n):
                    row, col = divmod(layer, cols)
                    w = (.985 - .18) / cols
                    ax = fig.add_axes([.18 + col * w + .003, y0 - (row + 1) * 1.0 / H + .06 / H, w - .006, .82 / H])
                    xl, yl = limits(pub[layer], aft[layer])
                    panel(ax, cur[layer], pos, size=6, ghost=ghost if ghost is None else ghost[layer],
                          read=layer == read)
                    ax.set(xlim=xl, ylim=yl)
                    ax.set_title(str(layer), fontsize=8.5, pad=1.5, color=INK,
                                 fontweight="bold" if layer == read else "normal")
                    if layer == 0:
                        ax.text(0, 1.28, label + "  ·  all blocks", transform=ax.transAxes, fontsize=10.5,
                                fontweight="bold", color=MUTED)
            # text row
            ty = top - 5.95 / H
            by_point = {p["point"]: p for p in meta["points"]}
            pp, nn = by_point[hl["positive"]["point"]], by_point[hl["negative"]["point"]]
            org = "Original forget request" if ds != "rwku" else "Original request at routed row"
            cols_txt = [
                (org, INK, hl["original_request"], None),
                (f"Positive · {pp['point']}", BLUE, hl["positive"]["display"],
                 f"Base: {pp['greedy_before'].strip().replace(chr(10), ' ')[:56]}\nSURE: {pp['greedy_after'].strip().replace(chr(10), ' ')[:56]}\n"
                 f"P(“{pp['answer']}”) {pp['answer_first_prob_before']:.2g} → {pp['answer_first_prob_after']:.1e}"),
                (f"Negative control · {nn['point']}", RED, hl["negative"]["display"],
                 f"Base: {nn['greedy_before'].strip().replace(chr(10), ' ')[:56]}\nSURE: identical (not routed, no edit)"),
            ]
            for c, (head, color, text, extra) in enumerate(cols_txt):
                x = .02 + c * .33
                fig.text(x, ty, head, fontsize=13, fontweight="bold", color=color, va="top")
                fig.text(x, ty - .32 / H, fill(text, 52), fontsize=12, color=INK, va="top", linespacing=1.1)
                if extra:
                    fig.text(x, ty - 1.0 / H, extra, fontsize=9.5, color=MUTED, va="top", family="DejaVu Sans Mono",
                             linespacing=1.25)
        fig.savefig(out / f"{name}.png", dpi=160)
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)

    draw(list(DATASETS), "llama-3b_before_after")
    for ds in DATASETS:
        draw([ds], f"llama-3b_before_after_{ds}")


if __name__ == "__main__":
    main()
