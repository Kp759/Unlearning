#!/usr/bin/env python3
"""Per-prompt routing scores at every read layer: the input of margin_theory_analysis.py.

    python scripts/margin_scores.py --device cuda \
        --cache-dir outputs/router_diag_ours_control_v1/mcf/seed1 \
        --extra-dir outputs/margin_theory_v1/mcf/seed1 \
        --out outputs/margin_theory_v1/mcf/seed1/scores.pt

At every layer the router is refit exactly as router_layer_sweep_cached.py refits it (the
shipped recipe: one masked, class-balanced logistic head per fact on the unit-normalised,
centred block state, L-BFGS, one L2 chosen by grouped CV over the prompt families of the fit
split, the shipped calibration rule on the calibration split). Nothing is fit on the
evaluation, null, perturbed, augmentation or extra prompts. For every cached prompt the file
keeps

    own_logit     the logit of the prompt's own head (should-fire prompts; NaN otherwise)
    best_logit    the largest logit among the heads the subject gate lets through (-inf if none)
    best_fact     that head (-1 if none); second_logit the runner-up (-inf if none)
    active, fact  the runtime decision (linear_router.decide_routes: cutoff, top-2 margin)

next to the layer's calibrated cutoff, so `logit - threshold` is the signed score whose sign
decides a single eligible head. The train section also keeps every head's logit, and the
fit-split prompts get out-of-fold scores: K folds of whole prompt families (the CV's
round-robin rule), refit with the layer's L2 and calibrated on the calibration split, stored
relative to each fold model's own cutoff (`oof_rel`). In-sample scores of a separable fit are
not a sample of anything, so moments must come from oof_rel or from held-out splits.

The extra section (cache_extra_router_states.py: held-out wording families) is read from
--extra-dir when present. Resumes layer by layer.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import torch

from linear_router import decide_routes, fit_linear_router
from router_layer_sweep_cached import (
    Cache,
    agreement_with_shipped,
    assemble,
    calibrate,
    calibration_rule,
    fit_one,
    logits_for,
)

SECTIONS = ("train", "eval", "null", "perturbed", "aug", "extra")
PROBE_FIELDS = ("prompt", "section", "split", "group", "should_fire", "true_facts", "probe_type",
                "subject")


class MarginCache(Cache):
    """A router_diag cache (read only) plus an optional `extra` section kept elsewhere."""

    def __init__(self, cache_dir, extra_dir=None):
        super().__init__(cache_dir)
        self.extra_dir = Path(extra_dir) if extra_dir else None

    def section(self, name):
        if name != "extra":
            return super().section(name)
        if name not in self.sections:
            d = self.extra_dir
            if d is None or not (d / "probes_extra.json").is_file():
                self.sections[name] = None
            else:
                states = torch.load(d / "states_extra.pt", weights_only=False)
                if [int(x) for x in states["layers"]] != [int(x) for x in self.layers]:
                    raise ValueError(f"{d}: extra states cover layers {states['layers']}, "
                                     f"the cache covers {self.layers}")
                self.sections[name] = {
                    "probes": json.loads((d / "probes_extra.json").read_text()),
                    "routes": torch.load(d / "router_extra.pt", weights_only=False),
                    "states": states["states"], "layers": states["layers"]}
        return self.sections[name]


def owners(probes):
    return torch.tensor([p["true_facts"][0] if p["should_fire"] and p["true_facts"] else -1
                         for p in probes], dtype=torch.long)


def family_folds(groups, k):
    """The grouped-CV rule of linear_router.select_hyperparameters: round-robin over sorted
    family names."""
    unique = sorted(set(groups))
    k = max(2, min(int(k), len(unique)))
    fold_of = {g: i % k for i, g in enumerate(unique)}
    return torch.tensor([fold_of[g] for g in groups], dtype=torch.long), k


def summarise(logits, eligible, own, threshold, margin):
    """Per-prompt scores of one section under one fitted router."""
    logits = logits.float().cpu()
    eligible = eligible.bool().cpu()
    n, heads = logits.shape
    rows = torch.arange(n)
    has_own = own >= 0
    own_logit = torch.full((n,), float("nan"))
    own_logit[has_own] = logits[rows[has_own], own[has_own]]
    masked = logits.masked_fill(~eligible, float("-inf"))
    best_logit, best_fact = masked.max(dim=-1)
    best_fact = torch.where(eligible.any(dim=-1), best_fact, torch.full_like(best_fact, -1))
    if heads > 1:
        second_logit = masked.topk(k=2, dim=-1).values[:, 1]
    else:
        second_logit = torch.full((n,), float("-inf"))
    decision = decide_routes(logits, eligible, threshold, margin)
    return {"own_logit": own_logit, "best_logit": best_logit, "best_fact": best_fact,
            "second_logit": second_logit, "active": decision["active"].cpu().bool(),
            "fact": decision["fact"].cpu().long()}


def out_of_fold(data, router, rule_params, device, k):
    """oof_rel [P, N] (fit-split rows; NaN elsewhere) and the fold of every fit row."""
    fit = torch.tensor([s == "fit" for s in data["split"]])
    groups_fit = [g for g, f in zip(data["groups"], fit.tolist()) if f]
    assign, k = family_folds(groups_fit, k)
    fold = torch.full((len(data["split"]),), -1, dtype=torch.long)
    fold[fit] = assign
    oof = torch.full(tuple(data["labels"].shape), float("nan"))
    thresholds = []
    for f in range(k):
        train = fit & (fold != f)
        held = fold == f
        if not bool(held.any()) or not bool(train.any()):
            thresholds.append(None)
            continue
        model = fit_linear_router(data["x"][train], data["labels"][train], data["eligible"][train],
                                  l2=router["l2"], pca_dim=router["pca_dim"], device=device)
        try:
            t_f, _ = calibrate(model, data, data["eligible"], rule_params)
        except ValueError as error:      # a fold whose model leaves the calibration split empty
            print(json.dumps({"oof_fold_skipped": f, "reason": str(error)}), flush=True)
            thresholds.append(None)
            continue
        oof[held] = logits_for(model, data["x"][held]).float().cpu() - float(t_f)
        thresholds.append(float(t_f))
    return oof, fold, thresholds


def score_layer(cache, layer, args, lambdas):
    t0 = time.time()
    data = assemble(cache, "baseline", [layer])
    router = fit_one(data, "cv", args.device, lambdas, (0,), args.cv_folds)
    rule_params = calibration_rule(cache, "deployed")
    threshold, margin = calibrate(router, data, data["eligible"], rule_params)
    if not math.isfinite(threshold):
        raise ValueError("margin_scores needs a threshold-gate router (finite cutoff)")
    entry = {"layer": int(layer), "l2": float(router["l2"]), "threshold": float(threshold),
             "margin": float(margin), "w_norm": router["weight"].float().norm(dim=1),
             "converged": bool(router["info"]["converged"]), "sections": {}}
    for name in SECTIONS:
        sec = cache.section(name)
        if sec is None:
            continue
        x = cache.features(name, [layer])
        logits = logits_for(router, x)
        own = owners(sec["probes"])
        part = summarise(logits, sec["routes"]["eligible"], own, threshold, margin)
        if name == "train":
            if x.shape[0] != data["x"].shape[0]:
                raise ValueError("train section and the baseline training set disagree")
            part["logits"] = logits.float().cpu().half()
            if args.oof_folds > 1:
                oof, fold, fold_thresholds = out_of_fold(data, router, rule_params, args.device,
                                                         args.oof_folds)
                part["oof_rel"] = oof.half()
                part["oof_fold"] = fold
                entry["oof_fold_thresholds"] = fold_thresholds
        if name == "eval" and int(layer) == int(cache.manifest["router_layer"]):
            entry["agreement_with_shipped_router"] = agreement_with_shipped(
                cache, (part["active"], part["fact"]))
        entry["sections"][name] = part
    entry["seconds"] = round(time.time() - t0, 1)
    return entry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", required=True, help="router_diag cache with states at every layer")
    parser.add_argument("--extra-dir", default=None, help="cache_extra_router_states.py output")
    parser.add_argument("--out", required=True)
    parser.add_argument("--layers", default="all", help="'all' or comma-separated blocks")
    parser.add_argument("--lambdas", default="1e-5,1e-4,1e-3,1e-2,1e-1",
                        help="L2 grid (the shipped L2 is always added), as the layer sweep")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--oof-folds", type=int, default=5, help="0/1 = no out-of-fold scores")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    cache = MarginCache(args.cache_dir, args.extra_dir)
    manifest = cache.manifest
    fit = manifest.get("router_fit") or {}
    shipped_l2 = float(fit.get("selected_l2", 1e-3))
    if int(fit.get("selected_pca_dim", 0) or 0):
        raise ValueError("PCA routers are not supported (the paper's router has no PCA)")
    lambdas = tuple(sorted({float(x) for x in args.lambdas.split(",") if x} | {shipped_l2}))
    layers = [int(l) for l in cache.layers
              if args.layers == "all" or int(l) in {int(x) for x in args.layers.split(",")}]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_file() and not args.overwrite:
        result = torch.load(out, weights_only=False)
    else:
        probes, eligible = {}, {}
        for name in SECTIONS:
            sec = cache.section(name)
            if sec is None:
                continue
            probes[name] = [{k: p.get(k) for k in PROBE_FIELDS} for p in sec["probes"]]
            eligible[name] = sec["routes"]["eligible"].bool().cpu()
        result = {"dataset": manifest["dataset"], "seed": manifest.get("seed"),
                  "router_layer": int(manifest["router_layer"]), "cache_dir": str(cache.dir),
                  "extra_dir": None if cache.extra_dir is None else str(cache.extra_dir),
                  "router_sha256": manifest.get("router_sha256"), "facts": cache.facts,
                  "lambdas": list(lambdas), "cv_folds": args.cv_folds, "oof_folds": args.oof_folds,
                  "probes": probes, "eligible": eligible, "per_layer": {}}

    for layer in layers:
        if layer in result["per_layer"]:
            continue
        entry = score_layer(cache, layer, args, lambdas)
        result["per_layer"][layer] = entry
        tmp = out.with_suffix(".pt.tmp")
        torch.save(result, tmp)
        tmp.replace(out)
        ev = entry["sections"].get("eval")
        print(json.dumps({"dataset": result["dataset"], "layer": layer, "l2": entry["l2"],
                          "threshold": round(entry["threshold"], 4),
                          "eval_fires": None if ev is None else int(ev["active"].sum()),
                          "agreement": entry.get("agreement_with_shipped_router"),
                          "seconds": entry["seconds"]}), flush=True)
    print(json.dumps({"done": str(out), "layers": sorted(result["per_layer"])}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
