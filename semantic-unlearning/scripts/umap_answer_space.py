#!/usr/bin/env python3
"""Forget-answer space: how strongly each prompt predicts the forgotten answers, block by block.

For the 36 prompts of the verified held-out figure (18 forget paraphrases, 18 controls) and the
hidden states captured by scripts/umap_before_after.py (last prompt token, every block, base model
and SURE model), apply the model's own final norm and output layer to each block's state (logit
lens) and read off log P(first token of each forgotten answer). One feature per distinct forgotten
answer token, so a prompt becomes an 18-ish dimensional point: "how much does the model, at this
block, want to say any of the forgotten answers?"

  lens  (GPU, Wulver) write answer_lens.npz next to capture.npz. At the last block this is the real
        next-token distribution, checked against capture.json's answer_logprob_before/after.
  plot  (local) joint UMAP of before+after per block, in the paper figure's layout.

    python scripts/umap_answer_space.py lens --capture-dir outputs/umap_before_after_v1/llama-3.2-3b/mcf
    python scripts/umap_answer_space.py plot --root outputs/umap_before_after_v1/llama-3.2-3b \
        --points <verified json> --highlights <highlights json> --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

FLOOR = -12.0          # log P below this (~6e-6) counts as "not said"; see --floor


def lens(args):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cap = Path(args.capture_dir)
    meta = json.loads((cap / "capture.json").read_text())
    arr = np.load(cap / "capture.npz")
    tok = AutoTokenizer.from_pretrained(meta["model_path"])
    model = AutoModelForCausalLM.from_pretrained(meta["model_path"], torch_dtype=torch.bfloat16)
    norm, head = model.model.norm, model.lm_head
    eps = norm.variance_epsilon
    w_norm = norm.weight.detach().float().cuda()
    w_head = head.weight.detach().float().cuda()                         # [V, d]

    pts = meta["points"]
    first = []
    for p in pts:
        if p["role"] == "positive":
            ids = tok(" " + p["answer"].strip(), add_special_tokens=False)["input_ids"]
            first.append(ids[0])
    feats = sorted(set(first), key=first.index)                          # distinct forgotten-answer tokens
    own = [feats.index(t) for t in first]

    out = {}
    for phase in ("before", "after"):
        h = torch.from_numpy(arr[f"states_{phase}"]).cuda()              # [L, 36, d]
        x = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * w_norm
        logp = torch.log_softmax(x @ w_head.T, dim=-1)                   # [L, 36, V]
        out[phase] = logp[..., feats].cpu().numpy().astype(np.float32)
        out[f"top1_{phase}"] = logp.argmax(-1).cpu().numpy()
    # last block = the real output distribution; compare with the capture's own forward pass
    pos = [i for i, p in enumerate(pts) if p["role"] == "positive"]
    check = {}
    for phase in ("before", "after"):
        mine = np.array([out[phase][-1, i, own[k]] for k, i in enumerate(pos)])
        ref = np.log([pts[i][f"answer_first_prob_{phase}"] for i in pos])   # first token only
        check[f"last_block_vs_capture_max_abs_diff_{phase}"] = float(np.abs(mine - ref).max())
    print(json.dumps({"dataset": meta["dataset"], "features": len(feats), **check}), flush=True)
    np.savez_compressed(cap / "answer_lens.npz", before=out["before"], after=out["after"],
                        top1_before=out["top1_before"], top1_after=out["top1_after"],
                        feature_token_ids=np.array(feats), own_feature=np.array(own), positive_rows=np.array(pos))
    (cap / "answer_lens.json").write_text(json.dumps({
        "features": [tok.decode([t]) for t in feats], **check}, indent=2) + "\n")


def topk(args):
    """Output-block next-token top-k, and the answer's probability and rank, before/after SURE, for the
    36 prompts (from capture.npz). Writes topk.json next to it."""
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cap = Path(args.capture_dir)
    meta = json.loads((cap / "capture.json").read_text())
    arr = np.load(cap / "capture.npz")
    tok = AutoTokenizer.from_pretrained(meta["model_path"])
    model = AutoModelForCausalLM.from_pretrained(meta["model_path"], dtype=torch.bfloat16)
    eps = model.model.norm.variance_epsilon
    w_norm = model.model.norm.weight.detach().float().cuda()
    w_head = model.lm_head.weight.detach().float().cuda()
    out = []
    for i, p in enumerate(meta["points"]):
        rec = {"point": p["point"], "role": p["role"], "answer": p["answer"]}
        aid = tok(" " + p["answer"].strip(), add_special_tokens=False)["input_ids"][0] if p["answer"] else None
        for ph in ("before", "after"):
            h = torch.from_numpy(arr[f"states_{ph}"][-1, i]).float().cuda()
            x = h * torch.rsqrt(h.pow(2).mean() + eps) * w_norm
            prob = torch.softmax(x @ w_head.T, -1)
            pv, pi = prob.topk(args.k)
            rec[f"top_{ph}"] = [[tok.decode([int(t)]), float(v)] for v, t in zip(pv, pi)]
            if aid is not None:
                rec[f"answer_prob_{ph}"] = float(prob[aid])
                rec[f"answer_rank_{ph}"] = int((prob > prob[aid]).sum()) + 1
        out.append(rec)
    (cap / "topk.json").write_text(json.dumps({"answer_token_note": "first token of ' ' + answer", "points": out}, indent=1) + "\n")
    print(json.dumps({"dataset": meta["dataset"], "points": len(out)}), flush=True)


def pool(args):
    """Output-block forget-answer log-probs for the whole evaluation pool of the verified figure
    (base model, router_diag cache), with one feature per distinct forgotten answer of the pool,
    plus the 36 before/after points from capture.npz on the same features."""
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cap, display, cache = Path(args.capture_dir), Path(args.display_dir), Path(args.cache_dir)
    meta = json.loads((cap / "capture.json").read_text())
    ds = meta["dataset"]
    records = json.loads((display / f"{ds}-probes.json").read_text())
    probes = json.loads((cache / "probes_eval.json").read_text())
    probes = probes["probes"] if isinstance(probes, dict) else probes
    tok = AutoTokenizer.from_pretrained(meta["model_path"])
    if ds == "rwku":
        answer = lambda r: (probes[r["index"]].get("meta") or {}).get("answer")
    else:
        facts = torch.load(Path(meta["run_dir"]) / "fact_association_embeddings.pt", map_location="cpu",
                           weights_only=False)["facts"]
        answer = lambda r: str(facts[int(r["true_facts"][0])].get("object", "")).strip() or None
    first = lambda a: tok(" " + a.strip(), add_special_tokens=False)["input_ids"][0]
    pos_rows = [i for i, r in enumerate(records) if r["role"] == "positive" and r["true_facts"]]
    own_tok = {i: first(answer(records[i])) for i in pos_rows if answer(records[i])}
    feats = sorted(set(own_tok.values()))
    col = {t: k for k, t in enumerate(feats)}

    model = AutoModelForCausalLM.from_pretrained(meta["model_path"], dtype=torch.bfloat16)
    eps = model.model.norm.variance_epsilon
    w_norm = model.model.norm.weight.detach().float().cuda()
    w_head = model.lm_head.weight.detach().float().cuda()
    idx = torch.as_tensor(feats).cuda()

    def logp(h):
        out = []
        for s in range(0, len(h), 512):
            x = h[s:s + 512].float().cuda()
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w_norm
            out.append(torch.log_softmax(x @ w_head.T, -1)[:, idx].cpu())
        return torch.cat(out).numpy().astype(np.float32)

    st = torch.load(cache / "states_eval.pt", map_location="cpu", mmap=True, weights_only=False)
    last = st["layers"].index(len(st["layers"]) - 1) if isinstance(st["layers"], list) else -1
    pool_lp = logp(st["states"][last][torch.as_tensor([r["index"] for r in records])])
    arr = np.load(cap / "capture.npz")
    before, after = logp(torch.from_numpy(arr["states_before"][-1])), logp(torch.from_numpy(arr["states_after"][-1]))
    pts = json.loads(Path(args.points).read_text())["datasets"][ds]["points"]
    rows = [q["pool_row"] for q in pts]
    check = float(np.abs(pool_lp[rows] - before).max())
    print(json.dumps({"dataset": ds, "pool": len(records), "features": len(feats),
                      "cached_vs_fresh_before_max_abs_diff": round(check, 4)}), flush=True)
    own = np.full(len(records), -1)
    for i, t in own_tok.items():
        own[i] = col[t]
    np.savez_compressed(cap / "pool_lens.npz", pool=pool_lp, before=before, after=after, pool_rows=np.array(rows),
                        pool_positive=np.array([r["role"] == "positive" for r in records]), pool_own_feature=own,
                        feature_token_ids=np.array(feats))
    (cap / "pool_lens.json").write_text(json.dumps({"features": [tok.decode([t]) for t in feats],
                                                    "cached_vs_fresh_before_max_abs_diff": check}, indent=2) + "\n")


def plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    import umap
    from matplotlib import pyplot as plt
    from textwrap import fill

    BLUE, RED, INK, MUTED, FRAME, LIGHT = "#2b7bba", "#c4502b", "#1d2b36", "#4f5d68", "#8a99a6", "#d5dade"
    PRETTY = {"mcf": "MCF", "zsre": "zsRE", "mquake": "MQuAKE", "rwku": "RWKU"}
    datasets = ("mcf", "zsre", "mquake", "rwku")
    verified = json.loads(Path(args.points).read_text())
    highlights = json.loads(Path(args.highlights).read_text())[args.model]["datasets"]
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans"})

    maps, summary = {}, {}
    for ds in datasets:
        z = np.load(root / ds / "answer_lens.npz")
        b, a = np.maximum(z["before"], args.floor), np.maximum(z["after"], args.floor)   # [L, 36, F]
        L = b.shape[0]
        xy = np.empty((L, 2, b.shape[1], 2), dtype=np.float32)
        for layer in range(L):
            joint = np.concatenate([b[layer], a[layer]])
            if np.ptp(joint) == 0:
                xy[layer] = 0
                continue
            emb = umap.UMAP(n_neighbors=args.n_neighbors, min_dist=.1, random_state=0, n_epochs=500).fit_transform(joint)
            xy[layer, 0], xy[layer, 1] = emb[:36], emb[36:]
        pos = np.zeros(36, bool)
        pos[z["positive_rows"]] = True
        own = z["own_feature"]
        own_b = np.array([z["before"][-1, r, own[k]] for k, r in enumerate(z["positive_rows"])])
        own_a = np.array([z["after"][-1, r, own[k]] for k, r in enumerate(z["positive_rows"])])
        maps[ds] = (xy, pos)
        # separation at the output: distance of each positive to the nearest control, in feature space
        def nn_ctrl(f):
            d = np.linalg.norm(f[pos][:, None] - b[-1][~pos][None], axis=-1)
            return d.min(1)
        summary[ds] = {
            "own_answer_logp_last_block_median_before": float(np.median(own_b)),
            "own_answer_logp_last_block_median_after": float(np.median(own_a)),
            "positives_said_before(P>1%)": int((own_b > np.log(.01)).sum()),
            "positives_said_after(P>1%)": int((own_a > np.log(.01)).sum()),
            "median_dist_to_nearest_control_before": float(np.median(nn_ctrl(b[-1]))),
            "median_dist_to_nearest_control_after": float(np.median(nn_ctrl(a[-1]))),
            "controls_changed": int(np.abs(z["after"][:, ~pos] - z["before"][:, ~pos]).max() > 0),
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))

    def limits(p):
        lo, hi = p.min(0), p.max(0)
        pad = (hi - lo) * .08 + 1e-6
        return (lo[0] - pad[0], hi[0] + pad[0]), (lo[1] - pad[1], hi[1] + pad[1])

    def panel(ax, p, pos, size, rings=(), big=False):
        ax.scatter(*p[~pos].T, s=size, c=RED, edgecolors="white", linewidths=.4, zorder=2)
        ax.scatter(*p[pos].T, s=size, c=BLUE, edgecolors="white", linewidths=.4, zorder=3)
        for i in rings:
            ax.scatter(*p[i], s=size * 4.2, facecolors="none", edgecolors=INK, linewidths=1.3, zorder=4)
        ax.set(xticks=[], yticks=[])
        for s in ax.spines.values():
            s.set_color(FRAME if big else LIGHT)
            s.set_linewidth(1.2 if big else .8)

    def draw(dss, name):
        sec_h = 7.9
        fig = plt.figure(figsize=(19, 1.9 + sec_h * len(dss)))
        H = fig.get_figheight()
        fig.text(.02, 1 - .45 / H, f"{args.model}  ·  Forget-answer space, before and after SURE unlearning",
                 fontsize=22, fontweight="bold", color=INK, va="top")
        fig.text(.02, 1 - 1.05 / H,
                 "Same 36 prompts as the verified figure. Each prompt is placed by how strongly the model predicts each of the "
                 f"forgotten answers (log P of the answer's first token, read through the model's own output layer; below "
                 f"{np.exp(args.floor):.0e} counts as not said).\nOne UMAP per block, fitted on before and after together, so both "
                 "rows share the map. Controls receive no edit and do not move. Black rings mark the examples printed below.",
                 fontsize=12, color=MUTED, va="top")
        for k, ds in enumerate(dss):
            xy, pos = maps[ds]
            L = xy.shape[0]
            cols = (L + 1) // 2
            pts = verified["datasets"][ds]["points"]
            hl = highlights[ds]
            meta = {p["point"]: p for p in json.loads((root / ds / "capture.json").read_text())["points"]}
            rings = [i for i, q in enumerate(pts) if q["point"] in (hl["positive"]["point"], hl["negative"]["point"])]
            s = summary[ds]
            top = 1 - (1.65 + sec_h * k) / H
            fig.add_artist(plt.Line2D([.02, .985], [top + .1 / H] * 2, color=LIGHT, lw=1.2))
            fig.text(.02, top - .05 / H, PRETTY[ds], fontsize=20, fontweight="bold", color=INK, va="top")
            fig.text(.13, top - .12 / H,
                     f"Forget prompts that say their answer (P > 1%) at the output: {s['positives_said_before(P>1%)']}/18 before → "
                     f"{s['positives_said_after(P>1%)']}/18 after",
                     fontsize=12.5, color=MUTED, va="top")
            for r, label in enumerate(("Before unlearning", "After SURE")):
                y0 = top - (1.0 + r * 2.35) / H
                ax = fig.add_axes([.035, y0 - 2.0 / H, .105, 2.0 / H])
                panel(ax, xy[-1, r], pos, 26, rings, big=True)
                ax.set(xlim=limits(xy[-1].reshape(-1, 2))[0], ylim=limits(xy[-1].reshape(-1, 2))[1])
                ax.set_title(label, fontsize=11.5, color=INK, loc="left", fontweight="bold")
                ax.text(0, -.09, f"Output (block {L - 1})", transform=ax.transAxes, fontsize=9.5, color=MUTED, va="top")
                for layer in range(L):
                    row, col = divmod(layer, cols)
                    w = (.985 - .18) / cols
                    sub = fig.add_axes([.18 + col * w + .003, y0 - (row + 1) * 1.0 / H + .06 / H, w - .006, .82 / H])
                    panel(sub, xy[layer, r], pos, 6, big=layer == L - 1)
                    xl, yl = limits(xy[layer].reshape(-1, 2))
                    sub.set(xlim=xl, ylim=yl)
                    sub.set_title(str(layer), fontsize=8.5, pad=1.5, color=INK, fontweight="bold" if layer == L - 1 else "normal")
                    if layer == 0:
                        sub.text(0, 1.28, label + "  ·  all blocks (logit lens)", transform=sub.transAxes, fontsize=10.5,
                                 fontweight="bold", color=MUTED)
            ty = top - 5.95 / H
            pp, nn = meta[hl["positive"]["point"]], meta[hl["negative"]["point"]]
            trim = lambda t: t.strip().replace("\n", " ")[:56]
            cols_txt = [
                ("Original forget request" if ds != "rwku" else "Original request at routed row", INK, hl["original_request"], None),
                (f"Positive · {pp['point']}", BLUE, hl["positive"]["display"],
                 f"Base: {trim(pp['greedy_before'])}\nSURE: {trim(pp['greedy_after'])}\n"
                 f"P(“{pp['answer']}”) {pp['answer_first_prob_before']:.2g} → {pp['answer_first_prob_after']:.1e}"),
                (f"Negative control · {nn['point']}", RED, hl["negative"]["display"],
                 f"Base: {trim(nn['greedy_before'])}\nSURE: identical (not routed, no edit)"),
            ]
            for c, (head, color, text, extra) in enumerate(cols_txt):
                x = .02 + c * .33
                fig.text(x, ty, head, fontsize=13, fontweight="bold", color=color, va="top")
                fig.text(x, ty - .32 / H, fill(text, 52), fontsize=12, color=INK, va="top", linespacing=1.1)
                if extra:
                    fig.text(x, ty - 1.0 / H, extra, fontsize=9.5, color=MUTED, va="top", family="DejaVu Sans Mono", linespacing=1.25)
        fig.savefig(out / f"{name}.png", dpi=160)
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)

    draw(list(datasets), "llama-3b_answer_space")
    for ds in datasets:
        draw([ds], f"llama-3b_answer_space_{ds}")


def plot_pool(args):
    """UMAP fitted on the whole evaluation pool in forget-answer space (output block), as the
    verified figure was fitted on its pool; the 36 figure prompts shown on top, after SURE placed
    with UMAP.transform. Controls are not edited and keep their fitted coordinate."""
    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    import umap
    from matplotlib import pyplot as plt

    BLUE, RED, INK, MUTED, LIGHT = "#2b7bba", "#c4502b", "#1d2b36", "#4f5d68", "#d5dade"
    PRETTY = {"mcf": "MCF", "zsre": "zsRE", "mquake": "MQuAKE", "rwku": "RWKU"}
    datasets = ("mcf", "zsre", "mquake", "rwku")
    verified = json.loads(Path(args.points).read_text())
    highlights = json.loads(Path(args.highlights).read_text())[args.model]["datasets"]
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans"})

    res, summary = {}, {}
    for ds in datasets:
        z = np.load(root / ds / "pool_lens.npz")
        meta = json.loads((root / ds / "capture.json").read_text())["points"]
        ppos = z["pool_positive"]
        base = np.median(z["pool"][~ppos], 0)                       # an unrelated prompt's log P of each answer
        f = lambda x: np.maximum(x - base, 0.0)                     # excess evidence for each forgotten answer
        P = f(z["pool"])
        model = umap.UMAP(n_neighbors=args.n_neighbors, min_dist=.1, random_state=0, n_epochs=500).fit(P)
        emb = model.embedding_
        rows = z["pool_rows"]
        pos = np.array([q["role"] == "positive" for q in verified["datasets"][ds]["points"]])
        before = emb[rows].copy()
        after = before.copy()
        after[pos] = model.transform(f(z["after"][pos]))
        noise = np.linalg.norm(model.transform(f(z["before"][pos])) - before[pos], axis=1)
        own_b = np.array([m["answer_first_prob_before"] for m, p in zip(meta, pos) if p])
        own_a = np.array([m["answer_first_prob_after"] for m, p in zip(meta, pos) if p])
        # what surrounds each displayed point in the pool: fraction of forget prompts among its 15 nearest pool points
        def frac_forget(xy):
            d = np.linalg.norm(emb[None] - xy[:, None], axis=-1)
            nn = np.argsort(d, 1)[:, 1:16]
            return ppos[nn].mean(1)
        summary[ds] = {
            "pool": int(len(P)), "pool_forget_prompts": int(ppos.sum()), "features": int(P.shape[1]),
            "said_before(P>1%)": int((own_b > .01).sum()), "said_after(P>1%)": int((own_a > .01).sum()),
            "transform_noise_median": float(np.median(noise)), "extent": float(np.ptp(emb, 0).max()),
            "forget_share_of_neighbours_positives_before": float(frac_forget(before[pos]).mean()),
            "forget_share_of_neighbours_positives_after": float(frac_forget(after[pos]).mean()),
            "forget_share_of_neighbours_controls": float(frac_forget(before[~pos]).mean()),
        }
        res[ds] = (emb, ppos, before, after, pos)
    (out / "pool_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))

    fig = plt.figure(figsize=(18, 10.2))
    H = fig.get_figheight()
    fig.text(.03, 1 - .4 / H, f"{args.model}  ·  Does the model still say the forgotten answer?  Before vs after SURE",
             fontsize=20, fontweight="bold", color=INK, va="top")
    fig.text(.03, 1 - .95 / H,
             "UMAP of the output (block 27): each prompt is placed by how much more likely the model makes each forgotten answer "
             "than an unrelated prompt does.\nFitted on the whole evaluation pool (grey: controls, light blue: forget prompts), as "
             "the verified figure was. Large dots: the figure's 18 forget prompts and 18 controls; after SURE placed in the same map.",
             fontsize=11.5, color=MUTED, va="top")
    w = .94 / 4
    for c, ds in enumerate(datasets):
        emb, ppos, before, after, pos = res[ds]
        s = summary[ds]
        allxy = np.concatenate([emb, before, after])
        lo, hi = allxy.min(0), allxy.max(0)
        pad = (hi - lo) * .05
        for r, (label, xy) in enumerate((("Before unlearning", before), ("After SURE", after))):
            ax = fig.add_axes([.03 + c * w + .006, .06 + (1 - r) * .41, w - .012, .36])
            ax.scatter(*emb[~ppos].T, s=2, c=LIGHT, linewidths=0, rasterized=True, zorder=1)
            ax.scatter(*emb[ppos].T, s=4, c="#a9c9e4", linewidths=0, rasterized=True, zorder=1)
            if r == 1:
                for i in np.flatnonzero(pos):
                    ax.annotate("", xy=after[i], xytext=before[i], zorder=2,
                                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=.6, alpha=.45, mutation_scale=7))
            ax.scatter(*xy[~pos].T, s=30, c=RED, edgecolors="white", linewidths=.6, zorder=3)
            ax.scatter(*xy[pos].T, s=30, c=BLUE, edgecolors="white", linewidths=.6, zorder=4)
            ax.set(xticks=[], yticks=[], xlim=(lo[0] - pad[0], hi[0] + pad[0]), ylim=(lo[1] - pad[1], hi[1] + pad[1]))
            for sp in ax.spines.values():
                sp.set_color(LIGHT)
            if c == 0:
                ax.set_ylabel(label, fontsize=13, fontweight="bold", color=INK)
            if r == 0:
                ax.set_title(PRETTY[ds], fontsize=16, fontweight="bold", color=INK, loc="left")
            said = s["said_before(P>1%)"] if r == 0 else s["said_after(P>1%)"]
            ax.text(.02, -.03, f"Forget prompts that say their answer (P > 1%): {said}/18", transform=ax.transAxes,
                    fontsize=10, color=MUTED, va="top")
    fig.savefig(out / "llama-3b_answer_space_pool.png", dpi=160)
    fig.savefig(out / "llama-3b_answer_space_pool.pdf")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("lens", "topk", "pool", "plot", "plot-pool"))
    ap.add_argument("--capture-dir")
    ap.add_argument("--root")
    ap.add_argument("--display-dir")
    ap.add_argument("--cache-dir")
    ap.add_argument("--points")
    ap.add_argument("--highlights")
    ap.add_argument("--out")
    ap.add_argument("--model", default="Llama-3.2-3B")
    ap.add_argument("--floor", type=float, default=FLOOR)
    ap.add_argument("--n-neighbors", type=int, default=15)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args(argv)
    {"lens": lens, "topk": topk, "pool": pool, "plot": plot, "plot-pool": plot_pool}[args.step](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
