#!/usr/bin/env python3
"""Put the SURE model's states into the exact UMAP of the verified held-out figure (3B).

The verified figure (sure-full-eval-display, Llama-3.2-3B) was built per block l from a score
matrix [pool, heads]: block 19 = the shipped classifier's stage-1 logits, every other block = a
diagnostic head refitted on the router_diag cache (fit_heads.py). cuML UMAP was fitted on the
whole evaluation pool, and the figure shows 36 of those rows.

  score    (GPU) refit the diagnostic heads exactly as fit_heads.py did, check they reproduce
           the saved score matrix, then score the before/after states captured by
           scripts/umap_before_after.py (capture.npz) at every block.
  project  (GPU, cuML) refit the figure's UMAP on the saved pool scores, check the 36 published
           coordinates are reproduced, then place the after points (and, as a control, the
           freshly captured before points) into that same map with UMAP.transform.

    python -S -u scripts/umap_paper_after.py score   --dataset mcf --display-dir ... --cache-dir ... \
        --capture-dir outputs/umap_before_after_v1/llama-3.2-3b/mcf --points <verified json>
    python -S -u scripts/umap_paper_after.py project --dataset mcf --display-dir ... \
        --capture-dir outputs/umap_before_after_v1/llama-3.2-3b/mcf --points <verified json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

UMAP_PARAMS = dict(n_neighbors=5, min_dist=.1, metric="euclidean", random_state=0, n_epochs=500)


def score(args):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from router_layer_sweep_cached import Cache, assemble, deployed, fit_one, logits_for
    from linear_router import score_queries

    ds = args.dataset
    display, capture = Path(args.display_dir), Path(args.capture_dir)
    points = json.loads(Path(args.points).read_text())["datasets"][ds]["points"]
    records = json.loads((display / f"{ds}-probes.json").read_text())
    saved = np.load(display / f"{ds}.npy", mmap_mode="r")                 # [L, pool, heads]
    pool_rows = [q["pool_row"] for q in points]
    if [records[r]["index"] for r in pool_rows] != [q["eval_index"] for q in points]:
        raise SystemExit("pool_row of the verified JSON does not point at the figure's evaluation rows")
    arr = np.load(capture / "capture.npz")
    states = {"before": torch.from_numpy(arr["states_before"]), "after": torch.from_numpy(arr["states_after"])}

    cache = Cache(Path(args.cache_dir))
    cache.sections["aug"] = None                                           # as fit_heads.py
    ev = cache.section("eval")
    ids = [r["index"] for r in records]
    router = torch.load(Path(cache.manifest["router_dir"]) / "fact_association_embeddings.pt",
                        map_location="cpu", weights_only=False)
    stage1_bias = (router.get("bias_calibration") or {}).get("stage1_bias")
    if stage1_bias is None:
        raise SystemExit("router has no stage-1 bias")
    head_index = router.get("head_index")

    def stage1(x):
        z = score_queries(x.float(), router["router_weight"], stage1_bias,
                          router["feature_mean"], router.get("feature_components"))
        return z if head_index is None else z[:, torch.as_tensor(head_index)]

    sweep = [r for r in json.loads((cache.dir / "layer_sweep/sweep.json").read_text())["sweep"]
             if r["variant"] == "baseline" and r["rule"] == "deployed"]
    n_layers = saved.shape[0]
    out = {k: np.empty((n_layers, len(points), saved.shape[2]), dtype=np.float32) for k in states}
    checks = {}
    for r in sorted(sweep, key=lambda r: r["layers"][0]):
        layer, = r["layers"]
        if layer == cache.manifest["router_layer"]:
            pool_scores = ev["routes"]["stage1_logits"][ids].float()
            head = stage1
            recomputed = stage1(ev["states"][ev["layers"].index(layer)][ids].float())
        else:
            fit = fit_one(assemble(cache, "baseline", [layer]), (r["l2"], r["pca_dim"]), "cuda", None, None, None)
            fit = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in fit.items()}
            head = lambda x, fit=fit: logits_for(fit, F.normalize(x.float(), dim=-1))
            recomputed = logits_for(fit, cache.features("eval", [layer]).cpu())[ids]
            pool_scores = recomputed
        ref = torch.from_numpy(np.asarray(saved[layer]))
        for k, s in states.items():
            out[k][layer] = head(s[layer]).numpy()
        fresh_vs_saved = out["before"][layer] - ref[pool_rows].numpy()
        checks[layer] = {
            "refit_max_abs_diff_vs_saved_pool": float((recomputed - ref).abs().max()),
            "stage1_cached_vs_saved_max_abs_diff": float((pool_scores - ref).abs().max()),
            "fresh_before_vs_saved_max_abs_diff": float(np.abs(fresh_vs_saved).max()),
            "fresh_before_vs_saved_corr": float(np.corrcoef(out["before"][layer].ravel(), ref[pool_rows].numpy().ravel())[0, 1]),
        }
        print(json.dumps({"dataset": ds, "layer": layer, **{k: round(v, 6) for k, v in checks[layer].items()}}), flush=True)
    np.savez_compressed(capture / "paper_scores.npz", before=out["before"], after=out["after"])
    (capture / "paper_scores_checks.json").write_text(json.dumps(checks, indent=2) + "\n")


def project(args):
    import cupy as cp
    import cuml
    import numpy as np
    from cuml.manifold import UMAP

    ds = args.dataset
    display, capture = Path(args.display_dir), Path(args.capture_dir)
    verified = json.loads(Path(args.points).read_text())["datasets"][ds]
    points = verified["points"]
    published = np.asarray(verified["coordinates"], dtype=np.float32)     # [L, 36, 2]
    rows = [q["pool_row"] for q in points]
    saved = np.load(display / f"{ds}.npy", mmap_mode="r")
    scores = np.load(capture / "paper_scores.npz")
    cap = np.load(capture / "capture.npz")
    n_layers = saved.shape[0]
    after_xy = np.empty((n_layers, len(points), 2), dtype=np.float32)
    before_xy = np.empty_like(after_xy)
    checks = {}
    for layer in range(n_layers):
        model = UMAP(**UMAP_PARAMS, output_type="cupy")
        xy = cp.asnumpy(model.fit_transform(cp.asarray(saved[layer])))
        reproduced = float(np.abs(xy[rows] - published[layer]).max())
        # Points SURE does not change keep their published coordinate exactly.
        changed = np.flatnonzero(np.abs(cap["states_after"][layer] - cap["states_before"][layer]).max(axis=1) > 0)
        after_xy[layer] = published[layer]
        before_xy[layer] = cp.asnumpy(model.transform(cp.asarray(scores["before"][layer])))
        if len(changed):
            after_xy[layer, changed] = cp.asnumpy(model.transform(cp.asarray(scores["after"][layer][changed])))
        extent = float(np.ptp(xy, axis=0).max())
        noise = np.linalg.norm(before_xy[layer] - published[layer], axis=1)
        moved = np.linalg.norm(after_xy[layer] - published[layer], axis=1)
        checks[layer] = {"published_max_abs_diff": reproduced, "pool_extent": extent, "changed": int(len(changed)),
                         "transform_noise_median": float(np.median(noise)),
                         "after_shift_median_changed": float(np.median(moved[changed])) if len(changed) else 0.0}
        print(json.dumps({"dataset": ds, "layer": layer, **checks[layer]}), flush=True)
    np.savez_compressed(capture / "paper_xy.npz", published=published, after=after_xy, before_transform=before_xy)
    (capture / "paper_xy_checks.json").write_text(json.dumps({"cuml": cuml.__version__, **UMAP_PARAMS,
                                                              "layers": checks}, indent=2) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("score", "project"))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--display-dir", required=True, help="sure-full-eval-display: <ds>.npy, <ds>-probes.json")
    ap.add_argument("--capture-dir", required=True, help="umap_before_after.py capture output for this dataset")
    ap.add_argument("--points", required=True, help="the verified 'Coordinates and prompts' JSON")
    ap.add_argument("--cache-dir", help="router_diag cache (score step)")
    args = ap.parse_args(argv)
    score(args) if args.step == "score" else project(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
