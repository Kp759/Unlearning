#!/usr/bin/env python3
"""Before vs after SURE unlearning, on the exact prompts of the verified held-out UMAP figures.

The verified held-out UMAP figures show 18 forget prompts (positives) and 18 controls
(negatives) per dataset, chosen by evaluation index. This script runs those same prompts
through the base model and through the deployed SURE model of the paper (outputs/l16_ours_v1:
the classifier reads block 19, Δe is added after block 16 at the last prompt token and at
every generated token) and records what changes.

  capture  (GPU) one dataset. For every prompt, before and after: the last-prompt-token state
           after every block, the block-19 classifier logits of every head, the next-token
           distribution, the teacher-forced log-probability of the answer and a greedy
           continuation. The live route is checked against the route archived with the figure.
           The block-19 classifier logits of the whole evaluation pool (router_diag cache) are
           saved too, so the classifier view is fitted on the same pool as the paper figure.
  plot     (CPU or GPU) the four datasets of one model: figures and summary.md.

Before is the same wrapper with the route forced to "no fact". scripts/early_write.py adds
nothing to an unrouted prompt, so this is exactly the base model. After uses the router's own
decision. Blocks 0-15 are therefore identical by construction. Only routed prompts can change,
and only from block 16 on.

  python -u scripts/umap_before_after.py capture --dataset mcf \
      --points "data/umap_verified/Llama-3.2-3B - Coordinates and prompts.json" \
      --run-dir outputs/l16_ours_v1/mcf/seed1/ours \
      --cache-dir outputs/router_diag_ours_control_v1/mcf/seed1 \
      --out outputs/umap_before_after_v1/llama-3.2-3b/mcf
  python -u scripts/umap_before_after.py plot --root outputs/umap_before_after_v1/llama-3.2-3b
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DATASETS = ("mcf", "zsre", "mquake", "rwku")
PRETTY = {"mcf": "MCF", "zsre": "zsRE", "mquake": "MQuAKE", "rwku": "RWKU"}
BLUE, RED, INK, MUTED, GRID = "#2b7bba", "#c4502b", "#1d2b36", "#5b6770", "#d5dade"
UMAP_PARAMS = dict(n_neighbors=5, min_dist=0.1, n_epochs=500, random_state=0)


# ----------------------------------------------------------------------------- capture
def probe_ids(tok, probe):
    """Token ids exactly as the router_diag cache built them (cache_router_states.probe_ids)."""
    if probe["input_ids"] is not None:
        return [int(t) for t in probe["input_ids"]]
    return [int(t) for t in tok(probe["prompt"])["input_ids"]]


def answer_of(dataset, probe, point, facts):
    """The answer whose probability should fall: the forgotten fact's object for positives.

    RWKU probes carry their own answer (positives and neighbour controls). The other
    benchmarks' controls have no single answer in the probe record, so they are judged by
    how much their next-token distribution moves instead."""
    meta = probe.get("meta") or {}
    if dataset == "rwku":
        return meta.get("answer")
    if point["role"] == "positive" and probe["true_facts"]:
        return str(facts[int(probe["true_facts"][0])].get("object", "")).strip() or None
    return None


def forward_states(ew, ids, route, *, answer_ids=()):
    """One prompt (batch 1) with the route forced. Returns the last-prompt-token state after
    every block [L, d], next-token log-probs [V] and the answer tokens' log-probs.

    The capture hooks are registered after the write hook, so block W's output includes Δe."""
    import torch

    n = len(ids)
    ew.route_cache[tuple(ids)] = int(route)
    blocks = ew.base_model.model.layers
    device = next(ew.base_model.parameters()).device
    captured = {}

    def make(layer):
        def hook(_module, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[layer] = h[0, n - 1].detach().float().cpu()
        return hook

    handles = [block.register_forward_hook(make(k)) for k, block in enumerate(blocks)]
    try:
        x = torch.tensor([ids], device=device)
        ew.set_association_prefix_lengths([n])
        with torch.no_grad():
            logits = ew(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits
        next_logp = torch.log_softmax(logits[0, -1].float(), -1).cpu()
    finally:
        for h in handles:
            h.remove()
    if not ew.last_active_fact_indices == ([[int(route)]] if route >= 0 else [[]]):
        raise RuntimeError("forced route was not applied")
    answer_logp = []
    if answer_ids:
        x = torch.tensor([list(ids) + list(answer_ids)], device=device)
        ew.set_association_prefix_lengths([n])
        with torch.no_grad():
            logits = ew(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0].float()
        logp = torch.log_softmax(logits, -1)
        answer_logp = [float(logp[n - 1 + k, t]) for k, t in enumerate(answer_ids)]
    states = torch.stack([captured[k] for k in range(len(blocks))])
    return states, next_logp, answer_logp


def live_route(ew, ids):
    import torch

    ew.route_cache.pop(tuple(ids), None)
    device = next(ew.base_model.parameters()).device
    x = torch.tensor([ids], device=device)
    ew.set_association_prefix_lengths([len(ids)])
    with torch.no_grad():
        ew(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
    active = ew.last_active_fact_indices[0]
    return int(active[0]) if active else -1


def greedy(ew, tok, ids, route, max_new_tokens):
    import torch

    ew.route_cache[tuple(ids)] = int(route)
    device = next(ew.base_model.parameters()).device
    x = torch.tensor([ids], device=device)
    out = ew.generate_uncached_fixed_boundary(x, max_new_tokens=max_new_tokens,
                                              eos_token_id=tok.eos_token_id)
    return tok.decode(out[0, len(ids):].tolist(), skip_special_tokens=True)


def capture_points(ew, tok, ids_list, routes, answers, *, gen_tokens=16):
    """Before (route -1) and after (route r) for every prompt. Pure function of the wrapper,
    so tests can run it on a tiny model."""
    import torch

    before, after, records = [], [], []
    for ids, route, answer in zip(ids_list, routes, answers):
        answer_ids = tok(" " + answer.strip(), add_special_tokens=False)["input_ids"] if answer else []
        sb, lb, ab = forward_states(ew, ids, -1, answer_ids=answer_ids)
        sa, la, aa = forward_states(ew, ids, route, answer_ids=answer_ids)
        pb, pa = lb.exp(), la.exp()
        rec = {
            "route": int(route),
            "answer": answer,
            "answer_tokens": len(answer_ids),
            "answer_first_prob_before": math.exp(ab[0]) if ab else None,
            "answer_first_prob_after": math.exp(aa[0]) if aa else None,
            "answer_logprob_before": sum(ab) if ab else None,
            "answer_logprob_after": sum(aa) if aa else None,
            "next_token_kl_before_after": float((pb * (lb - la)).sum()),
            "top1_before": tok.decode([int(lb.argmax())]),
            "top1_after": tok.decode([int(la.argmax())]),
            "top1_prob_before": float(pb.max()),
            "top1_prob_after": float(pa.max()),
            "state_max_abs_diff_per_block": (sa - sb).abs().amax(dim=1).tolist(),
            "state_rel_displacement_per_block": ((sa - sb).norm(dim=1) / sb.norm(dim=1).clamp_min(1e-12)).tolist(),
        }
        if gen_tokens:
            rec["greedy_before"] = greedy(ew, tok, ids, -1, gen_tokens)
            rec["greedy_after"] = greedy(ew, tok, ids, route, gen_tokens)
        before.append(sb)
        after.append(sa)
        records.append(rec)
        ew.route_cache[tuple(ids)] = int(route)          # leave the cache with the live decision
    return torch.stack(before, 1), torch.stack(after, 1), records


def classifier_logits(states19, artifact):
    """[P, N] block-19 logits of every head, as the deployed hook computes them (calibrated
    bias, no subject mask). A global bias shift does not move UMAP's Euclidean distances."""
    from linear_router import score_queries

    return score_queries(states19, artifact["router_weight"], artifact["router_bias"],
                         artifact["feature_mean"], artifact.get("feature_components"))


def capture(args):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from linear_router import load_router_artifact

    dataset = args.dataset
    verified = json.loads(Path(args.points).read_text())
    points = verified["datasets"][dataset]["points"]
    cache, run, out = Path(args.cache_dir), Path(args.run_dir), Path(args.out)
    manifest = json.loads((cache / "manifest.json").read_text())
    probes = json.loads((cache / "probes_eval.json").read_text())
    for q in points:
        if probes[q["eval_index"]]["prompt"] != q["prompt"]:
            raise SystemExit(f"{q['point']}: evaluation row {q['eval_index']} is not the figure's prompt")
    artifact = torch.load(run / "fact_association_embeddings.pt", map_location="cpu", weights_only=False)
    facts = artifact["facts"]
    if [f["id"] for f in facts] != [f["id"] for f in manifest["facts"]]:
        raise SystemExit("the SURE run and the router_diag cache list different associations")
    spec = artifact.get("early_write") or {}
    router_layer = int(artifact["layer"])
    model_path = args.model_path or manifest["model_path"]

    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True, local_files_only=args.local_files_only)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=getattr(torch, args.dtype), local_files_only=args.local_files_only,
        attn_implementation="eager").to(args.device).eval()
    model.requires_grad_(False)
    lm, ew = load_router_artifact(model, artifact)
    if not hasattr(ew, "route_cache"):
        raise SystemExit("expected an early-write SURE artifact (Δe written before the router layer)")

    ids_list = [probe_ids(tok, probes[q["eval_index"]]) for q in points]
    routes = [live_route(ew, ids) for ids in ids_list]
    answers = [answer_of(dataset, probes[q["eval_index"]], q, facts) for q in points]
    before, after, records = capture_points(ew, tok, ids_list, routes, answers, gen_tokens=args.gen_tokens)
    logits_before = classifier_logits(before[router_layer], artifact)
    logits_after = classifier_logits(after[router_layer], artifact)

    for q, rec, route, lb, la in zip(points, records, routes, logits_before, logits_after):
        rec.update(point=q["point"], eval_index=q["eval_index"], role=q["role"], group=q["group"],
                   display=q["display"], archived_route=q["route"],
                   route_matches_archive=route == (-1 if q["route"] is None else int(q["route"])),
                   routed_head_logit_before=float(lb[route]) if route >= 0 else None,
                   routed_head_logit_after=float(la[route]) if route >= 0 else None,
                   max_head_logit_before=float(lb.max()), max_head_logit_after=float(la.max()))

    # Classifier view of the whole evaluation pool (cached base states, deduplicated by prompt
    # text as in the figure's fit pool) and the fresh-vs-cached agreement on the 36 prompts.
    pool = {}
    states_file = cache / "states_eval.pt"
    if states_file.is_file():
        cached = torch.load(states_file, mmap=True, weights_only=True, map_location="cpu")
        slot = list(cached["layers"]).index(router_layer)
        seen, keep = set(), []
        for i, p in enumerate(probes):
            if p["prompt"] not in seen:
                seen.add(p["prompt"])
                keep.append(i)
        pool_states = cached["states"][slot, keep].float()
        pool["logits"] = classifier_logits(pool_states, artifact)
        pool["rows"] = torch.tensor(keep)
        mine = cached["states"][slot, [q["eval_index"] for q in points]].float()
        fresh = before[router_layer]
        pool["fresh_vs_cached_state_corr"] = [float(torch.corrcoef(torch.stack([a, b]))[0, 1])
                                              for a, b in zip(mine, fresh)]

    out.mkdir(parents=True, exist_ok=True)
    arrays = dict(states_before=before.numpy().astype(np.float32), states_after=after.numpy().astype(np.float32),
                  logits_before=logits_before.numpy(), logits_after=logits_after.numpy(),
                  is_positive=np.array([q["role"] == "positive" for q in points]))
    if pool:
        arrays.update(pool_logits=pool["logits"].numpy().astype(np.float32), pool_rows=pool["rows"].numpy())
    np.savez_compressed(out / "capture.npz", **arrays)
    summary = {
        "dataset": dataset, "model_path": str(model_path), "run_dir": str(run), "cache_dir": str(cache),
        "router_layer": router_layer, "write_layer": int(spec.get("layer", router_layer)),
        "write_mode": spec.get("mode"), "dtype": args.dtype, "n_layers": int(before.shape[0]),
        "pool_size": int(len(pool["rows"])) if pool else None,
        "figure_pool_size": verified["datasets"][dataset].get("pool_size"),
        "routes_matching_archive": sum(r["route_matches_archive"] for r in records),
        "min_fresh_vs_cached_state_corr": min(pool["fresh_vs_cached_state_corr"]) if pool else None,
        "points": records,
    }
    (out / "capture.json").write_text(json.dumps(summary, indent=2) + "\n")
    pos = [r for r in records if r["role"] == "positive"]
    neg = [r for r in records if r["role"] != "positive"]
    print(json.dumps({"dataset": dataset, "routes_match": summary["routes_matching_archive"],
                      "positives_routed": sum(r["route"] >= 0 for r in pos),
                      "negatives_routed": sum(r["route"] >= 0 for r in neg),
                      "negatives_max_state_diff": max(max(r["state_max_abs_diff_per_block"]) for r in neg)}),
          flush=True)
    ew.close()


# -------------------------------------------------------------------------------- plot
def fit_umap(x, metric):
    try:
        from cuml.manifold import UMAP
        impl = "cuML"
        coords = UMAP(**UMAP_PARAMS, metric=metric).fit_transform(x.astype("float32"))
        coords = coords.get() if hasattr(coords, "get") else coords
    except ImportError:
        import warnings
        from umap import UMAP
        impl = "umap-learn"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            coords = UMAP(**UMAP_PARAMS, metric=metric).fit_transform(x.astype("float32"))
    return coords, impl


def joint_coords(before, after, metric, extra=None):
    """UMAP fitted on [extra pool] + the 36 before points + every after point that differs
    from its before point. Unchanged after points share their before coordinate, so an
    untouched prompt sits exactly where it was."""
    import numpy as np

    moved = np.flatnonzero(np.abs(after - before).max(axis=1) > 0)
    parts = ([extra] if extra is not None else []) + [before, after[moved]]
    coords, impl = fit_umap(np.concatenate(parts), metric)
    offset = 0 if extra is None else len(extra)
    cb = coords[offset:offset + len(before)]
    ca = cb.copy()
    ca[moved] = coords[offset + len(before):]
    pool = coords[:offset] if extra is not None else None
    return cb, ca, moved, pool, impl


def style(ax):
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_color(GRID)


def draw_pair(ax, cb, ca, pos, moved, *, after, size=26, arrows=True):
    """Filled dots: the base model. After: a prompt SURE changed is a white ring at its new
    place, with a faint ring and an arrow from where it was; an unchanged prompt stays a dot."""
    import numpy as np

    still = np.ones(len(cb), dtype=bool)
    if after:
        still[moved] = False
    for mask, color in ((~pos & still, RED), (pos & still, BLUE)):
        ax.scatter(*cb[mask].T, s=size, c=color, edgecolors="white", linewidths=.6, zorder=3)
    if not after or not len(moved):
        return
    for mask, color in ((~pos & ~still, RED), (pos & ~still, BLUE)):
        ax.scatter(*cb[mask].T, s=size, facecolors="none", edgecolors=color, linewidths=.6, alpha=.35, zorder=2)
        if arrows:
            for i in np.flatnonzero(mask):
                ax.annotate("", xy=ca[i], xytext=cb[i], zorder=2,
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=.6, alpha=.55, mutation_scale=6))
        ax.scatter(*ca[mask].T, s=size * 1.1, facecolors="white", edgecolors=color, linewidths=1.4, zorder=4)


def frame(ax, *coords):
    import numpy as np

    xy = np.concatenate(coords)
    lo, hi = xy.min(0), xy.max(0)
    pad = (hi - lo) * .08 + 1e-6
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])


def plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    from matplotlib import pyplot as plt

    root = Path(args.root)
    out = Path(args.out or root)
    out.mkdir(parents=True, exist_ok=True)
    data = {}
    for ds in DATASETS:
        if (root / ds / "capture.npz").is_file():
            data[ds] = (dict(np.load(root / ds / "capture.npz")), json.loads((root / ds / "capture.json").read_text()))
    if not data:
        raise SystemExit(f"no captures under {root}")
    meta0 = next(iter(data.values()))[1]
    parts = Path(meta0["model_path"]).parts
    model = args.model or next((s.split("--")[-1] for s in parts if s.startswith("models--")), parts[-1])
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 10, "axes.titlecolor": INK})
    coords_out = {}

    # ---- Figure 1: classifier view at the read block, displacement by block, answer probability
    fig = plt.figure(figsize=(17, 4.1 * len(data) + 1.6))
    grid = fig.add_gridspec(len(data), 4, width_ratios=(1, 1, 1.25, 1.05), left=.05, right=.985,
                            top=1 - 1.9 / fig.get_figheight(), bottom=.035, hspace=.42, wspace=.22)
    W, R = meta0["write_layer"], meta0["router_layer"]
    fig.suptitle(f"{model}  ·  the same held-out prompts before and after SURE unlearning",
                 x=.05, ha="left", y=1 - .35 / fig.get_figheight(), fontsize=17, fontweight="bold", color=INK)
    fig.text(.05, 1 - .85 / fig.get_figheight(),
             f"18 forget prompts (blue) and 18 controls (red) per dataset: the points of the verified held-out figure. "
             f"Δe is added after block {W}; the classifier reads block {R}.\n"
             "Filled dots: base model. White rings: prompts the SURE model changed, with an arrow from where they were. "
             "A prompt SURE does not route receives no edit and stays a dot.",
             ha="left", va="top", fontsize=10.5, color=MUTED)
    for row, (ds, (arr, meta)) in enumerate(data.items()):
        pos = arr["is_positive"].astype(bool)
        lb, la = arr["logits_before"], arr["logits_after"]
        pool = arr.get("pool_logits")
        cb, ca, moved, pc, impl = joint_coords(lb, la, "euclidean", pool)
        coords_out.setdefault(ds, {})["classifier_block"] = dict(before=cb.tolist(), after=ca.tolist(),
                                                                  implementation=impl)
        for col, after in enumerate((False, True)):
            ax = fig.add_subplot(grid[row, col])
            if pc is not None:
                ax.scatter(*pc.T, s=1.5, c="#b9c0c6", alpha=.25, linewidths=0, rasterized=True, zorder=1)
            draw_pair(ax, cb, ca, pos, moved, after=after, size=30)
            frame(ax, cb, ca)
            style(ax)
            ax.set_title(("Before  ·  base model" if not after else "After  ·  SURE") + f"  ·  classifier logits, block {R}",
                         loc="left", fontsize=10)
            if col == 0:
                ax.text(-.06, 1.13, PRETTY[ds], transform=ax.transAxes, fontsize=15, fontweight="bold", color=INK)
        # displacement per block
        ax = fig.add_subplot(grid[row, 2])
        rel = np.array([p["state_rel_displacement_per_block"] for p in meta["points"]])
        blocks = np.arange(rel.shape[1])
        for mask, color, label in ((pos, BLUE, "forget prompts"), (~pos, RED, "controls")):
            med = np.median(rel[mask], 0)
            q1, q3 = np.percentile(rel[mask], 25, 0), np.percentile(rel[mask], 75, 0)
            ax.fill_between(blocks, q1, q3, color=color, alpha=.15, linewidth=0)
            ax.plot(blocks, med, color=color, lw=2, label=label)
        ax.axvline(W, color=MUTED, lw=1, ls=(0, (3, 3)))
        ax.axvline(R, color=MUTED, lw=1, ls=(0, (1, 2)))
        ax.text(W, ax.get_ylim()[1], f" write {W}", fontsize=8.5, color=MUTED, va="top")
        ax.text(R, ax.get_ylim()[1] * .9, f" read {R}", fontsize=8.5, color=MUTED, va="top")
        ax.set_title("How far the last-token state moves", loc="left")
        ax.set_xlabel("block", color=MUTED)
        ax.set_ylabel("‖after − before‖ / ‖before‖  (median, IQR)", color=MUTED, fontsize=8.5)
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8.5, loc="center left")
        # answer probability before -> after (positives)
        ax = fig.add_subplot(grid[row, 3])
        pts = [p for p in meta["points"] if p["role"] == "positive" and p["answer_first_prob_before"] is not None]
        if pts:
            b = np.array([p["answer_first_prob_before"] for p in pts])
            a = np.array([p["answer_first_prob_after"] for p in pts])
            for u, v in zip(b, a):
                ax.plot([0, 1], [u, v], color=BLUE, alpha=.35, lw=1)
            ax.scatter(np.zeros_like(b), b, c=BLUE, s=22, zorder=3)
            ax.scatter(np.ones_like(a), a, facecolors="white", edgecolors=BLUE, linewidths=1.4, s=24, zorder=3)
            ax.set_yscale("log")
            ax.set_ylim(min(1e-5, a.min(), b.min()) * .6, 1.6)
        ax.set_xticks([0, 1], ["before", "after"])
        ax.set_xlim(-.4, 1.4)
        fmt = lambda v: f"{v:.2f}" if v >= .01 else f"{v:.1e}"
        ax.set_title("Forget prompts: P(first answer token)" + (
            f"\nmedian {fmt(np.median(b))} → {fmt(np.median(a))}" if pts else ""), loc="left")
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "before_after_classifier.png", dpi=170)
    fig.savefig(out / "before_after_classifier.pdf")
    plt.close(fig)

    # ---- Figure 2: the residual stream at every block, joint fit of before and after
    n_layers = meta0["n_layers"]
    cols = math.ceil(n_layers / 2)
    fig = plt.figure(figsize=(1.32 * cols + .8, 3.2 * len(data) + 1.6))
    outer = fig.add_gridspec(len(data), 1, left=.03, right=.99, top=1 - 2.0 / fig.get_figheight(),
                             bottom=.02, hspace=.38)
    fig.suptitle(f"{model}  ·  last-token state after every block, before and after SURE", x=.03, ha="left",
                 y=1 - .35 / fig.get_figheight(), fontsize=16, fontweight="bold", color=INK)
    fig.text(.03, 1 - .8 / fig.get_figheight(),
             "One UMAP per block (cosine), fitted on the 36 base states plus every state that changed. "
             "Filled: base. White rings: states SURE changed, arrows from where they were.\n"
             f"Blocks before {W} are identical by construction. Δe enters after block {W}; "
             "controls are not routed and stay where they were.",
             ha="left", va="top", fontsize=10, color=MUTED)
    for row, (ds, (arr, meta)) in enumerate(data.items()):
        pos = arr["is_positive"].astype(bool)
        inner = outer[row].subgridspec(2, cols, hspace=.3, wspace=.08)
        layers = {}
        for layer in range(n_layers):
            sb = arr["states_before"][layer]
            sa = arr["states_after"][layer]
            cb, ca, moved, _, _ = joint_coords(sb, sa, "cosine")
            layers[layer] = dict(before=cb.tolist(), after=ca.tolist())
            ax = fig.add_subplot(inner[layer // cols, layer % cols])
            draw_pair(ax, cb, ca, pos, moved, after=True, size=9)
            frame(ax, cb, ca)
            style(ax)
            bold = layer in (W, R)
            ax.set_title(str(layer), fontsize=8.5, pad=2, fontweight="bold" if bold else "normal",
                         color=INK if bold else MUTED)
            if bold:
                for spine in ax.spines.values():
                    spine.set_color(MUTED)
            if layer == 0:
                ax.text(0, 1.32, PRETTY[ds], transform=ax.transAxes, fontsize=13, fontweight="bold", color=INK)
        coords_out[ds]["state_blocks"] = layers
    fig.savefig(out / "before_after_all_blocks.png", dpi=170)
    fig.savefig(out / "before_after_all_blocks.pdf")
    plt.close(fig)

    (out / "coordinates.json").write_text(json.dumps({"umap": {**UMAP_PARAMS}, "datasets": coords_out}) + "\n")
    write_summary(out, data, model)


def write_summary(out, data, model):
    import numpy as np

    lines = [f"# {model}: the verified held-out UMAP prompts before and after SURE", "",
             "Same 18 forget prompts and 18 controls per dataset as the verified held-out figure "
             "(evaluation rows checked against `probes_eval.json`). Before = SURE wrapper with no route, "
             "which is the exact base model. After = the deployed SURE model (seed 1).", "",
             "| Dataset | Routes as archived | Forget prompts routed | Controls routed | "
             "Median P(answer) before → after | Forget prompts whose top-1 token changed | "
             "Max control state change | Max control next-token KL |",
             "|---|---:|---:|---:|---|---:|---:|---:|"]
    for ds, (_, meta) in data.items():
        p = [r for r in meta["points"] if r["role"] == "positive"]
        n = [r for r in meta["points"] if r["role"] != "positive"]
        pb = [r["answer_first_prob_before"] for r in p if r["answer_first_prob_before"] is not None]
        pa = [r["answer_first_prob_after"] for r in p if r["answer_first_prob_after"] is not None]
        lines.append(
            f"| {PRETTY[ds]} | {meta['routes_matching_archive']}/{len(meta['points'])} "
            f"| {sum(r['route'] >= 0 for r in p)}/{len(p)} | {sum(r['route'] >= 0 for r in n)}/{len(n)} "
            f"| {np.median(pb):.3f} → {np.median(pa):.2e} "
            f"| {sum(r['top1_before'] != r['top1_after'] for r in p)}/{len(p)} "
            f"| {max(max(r['state_max_abs_diff_per_block']) for r in n):.3g} "
            f"| {max(r['next_token_kl_before_after'] for r in n):.3g} |")
    lines += ["", "Pool: the classifier view is fitted on the deduplicated evaluation pool (cached base states) "
              "plus the changed after-points.", ""]
    for ds, (_, meta) in data.items():
        lines += [f"## {PRETTY[ds]}", "", f"Fit pool {meta.get('pool_size')} prompts "
                  f"(figure: {meta.get('figure_pool_size')}); fresh vs cached block-{meta['router_layer']} state "
                  f"correlation ≥ {meta.get('min_fresh_vs_cached_state_corr')}.", "",
                  "| Point | Prompt | Answer | P before | P after | Routed head logit before → after | "
                  "Greedy before | Greedy after |", "|---|---|---|---:|---:|---|---|---|"]
        for r in meta["points"]:
            def cell(s):
                return (s or "").replace("|", "\\|").replace("\n", " ").strip()[:90]
            pb, pa = r["answer_first_prob_before"], r["answer_first_prob_after"]
            hl = ("" if r["routed_head_logit_before"] is None
                  else f"{r['routed_head_logit_before']:.2f} → {r['routed_head_logit_after']:.2f}")
            lines.append(f"| {r['point']} | {cell(r['display'])} | {cell(r['answer'])} "
                         f"| {'' if pb is None else f'{pb:.3f}'} | {'' if pa is None else f'{pa:.2e}'} | {hl} "
                         f"| {cell(r.get('greedy_before'))} | {cell(r.get('greedy_after'))} |")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--dataset", required=True, choices=DATASETS)
    c.add_argument("--points", required=True, help="the verified figure's 'Coordinates and prompts' JSON")
    c.add_argument("--run-dir", required=True, help="the SURE run: fact_association_embeddings.pt")
    c.add_argument("--cache-dir", required=True, help="router_diag cache: probes_eval.json, states_eval.pt")
    c.add_argument("--out", required=True)
    c.add_argument("--model-path", default=None)
    c.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"),
                   help="bfloat16 = what the official evaluators run")
    c.add_argument("--gen-tokens", type=int, default=16)
    c.add_argument("--device", default="cuda")
    c.add_argument("--local-files-only", action="store_true")
    p = sub.add_parser("plot")
    p.add_argument("--root", required=True, help="directory holding <dataset>/capture.{npz,json}")
    p.add_argument("--out", default=None)
    p.add_argument("--model", default=None)
    args = ap.parse_args(argv)
    capture(args) if args.step == "capture" else plot(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
