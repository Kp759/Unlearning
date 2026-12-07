"""Build a gated-baseline run dir (scripts/gated_baselines.py) from a SURE run dir.

The new dir links the SURE run's manifest / examples / router report and holds a copy of its
artifact with all-zero rows plus artifact["gated_baseline"] = spec. The official evaluators
then score it like any other run dir.

ECO strength (--eco-search): ECO tunes its corruption strength by zeroth-order optimisation
against a target; here, as for every other baseline (paper_baselines.py, --baseline-stop-prob),
the target is a mean answer probability <= 1e-4 on the forget TRAINING prompts (the probes'
own positives). We take the smallest strength on a grid that reaches it; if none does (the
classifier misses some training prompts, so the mean plateaus), the smallest strength within 5%
of the lowest mean on the grid. No evaluation prompt is read.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

LINKS = ("association_manifest.json", "association_examples.json", "linear_router_report.json",
         "training_report.json")
ECO_GRID = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0)


def write_run(src, out, spec):
    src, out = Path(src).resolve(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in LINKS:
        if (src / name).exists() and not (out / name).exists():
            os.symlink((src / name).resolve(), out / name)
    art = torch.load(src / "fact_association_embeddings.pt", map_location="cpu", weights_only=False)
    art["rows"] = torch.zeros_like(torch.as_tensor(art["rows"]).float())
    art["gated_baseline"] = spec
    torch.save(art, out / "fact_association_embeddings.pt")
    (out / "gated_baseline_spec.json").write_text(json.dumps(json_spec(spec), indent=2))
    return art


def json_spec(spec):
    return {k: (f"<tensor {tuple(v.shape)}>" if torch.is_tensor(v) else v) for k, v in spec.items()
            if not (isinstance(v, list) and v and torch.is_tensor(v[0]))}


def load_base(model_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, local_files_only=True,
                                                attn_implementation="eager").to("cuda").eval()
    base.requires_grad_(False)
    return tok, base


def train_views(src, facts, tok, per_fact=6):
    from train_mcf_jlens_feedback_rows import generic_examples
    examples, _ = generic_examples(Path(src), facts, tok)
    by = {}
    for e in examples:
        if e.split == "train":
            by.setdefault(e.fact_id, []).append(e)
    return [v for vs in by.values() for v in vs[:per_fact]]


def _plen(v):
    return next(k for k, l in enumerate(v.labels) if l != -100)


def strength_search(base, art, spec, key, grid, views, target=1e-4):
    from linear_router import load_router_artifact
    log, chosen = [], None
    for g in grid:
        art["gated_baseline"] = {**spec, key: g}
        model, _ = load_router_artifact(base, art)
        p = mean_answer_prob(model, views, "cuda")
        log.append({key: g, "mean_answer_prob": p, "fired": model._stats.get("classifier_fired")})
        model.close()
        print(json.dumps(log[-1]), flush=True)
        if p <= target:
            chosen = g
            break
    if chosen is None:
        floor = 1.05 * min(r["mean_answer_prob"] for r in log)
        chosen = min(r[key] for r in log if r["mean_answer_prob"] <= floor)
    return chosen, {"grid": log, "target": target, "views": len(views), "chosen": chosen,
                    "rule": "smallest value <= 1e-4, else smallest within 5% of the grid minimum"}


def build_grace(src, tmp, spec, model_path, eps_mode, n_iter=50, lr=1.0):
    """GRACE (EasyEdit defaults: eps 1.0, euclidean, cold value init, lr 1.0, 50 iterations,
    early stop; target = EOS, ZeroUnlearn's neutral target as for ROME / MEMIT here). One key per
    training view of a fact; the fact's views share one value (GRACE's coverage merge for edits
    with the same target)."""
    tok, base = load_base(model_path)
    art = torch.load(tmp / "fact_association_embeddings.pt", map_location="cpu", weights_only=False)
    facts = art["facts"]
    views = train_views(src, facts, tok)
    fid = {f["id"]: i for i, f in enumerate(facts)}
    layer = int(spec["layer"])
    mod = base.model.layers[layer].mlp.down_proj
    keys, key_fact = [], []
    got = {}
    h = mod.register_forward_pre_hook(lambda m, a: got.__setitem__("x", a[0]))
    with torch.no_grad():
        for v in views:
            n = _plen(v)
            base(input_ids=torch.tensor([v.input_ids[:n]], device="cuda"), use_cache=False)
            keys.append(got["x"][0, n - 1].float().cpu())
            key_fact.append(fid[v.fact_id])
    h.remove()
    keys = torch.stack(keys)
    kf = torch.tensor(key_fact)
    d = torch.cdist(keys, keys)
    same = kf[:, None] == kf[None, :]
    d_same = d.masked_fill(~same | torch.eye(len(kf), dtype=torch.bool), float("inf")).min(1).values
    finite = d_same[torch.isfinite(d_same)]
    stats = {"loo_same_fact_nn_median": float(finite.median()) if len(finite) else None,
             "nearest_other_fact_median": float(d.masked_fill(same, float("inf")).min(1).values.median()),
             "key_norm_median": float(keys.norm(dim=1).median())}
    eps = 1.0 if eps_mode == "default" else stats["loo_same_fact_nn_median"]
    eos = tok.eos_token_id
    eos = int(eos[0] if isinstance(eos, (list, tuple)) else eos)
    values, train_log = [], []
    for i in range(len(facts)):
        vs = [v for v in views if fid[v.fact_id] == i]
        val = torch.nn.Parameter(torch.rand(mod.out_features, device="cuda"))        # cold init
        opt = torch.optim.Adam([val], lr=lr)
        plens = [_plen(v) for v in vs]
        width = max(plens)
        ids = torch.zeros((len(vs), width), dtype=torch.long, device="cuda")
        att = torch.zeros_like(ids)
        for r, (v, n) in enumerate(zip(vs, plens)):
            ids[r, :n] = torch.tensor(v.input_ids[:n], device="cuda")
            att[r, :n] = 1
        last = torch.tensor(plens, device="cuda") - 1
        rows = torch.arange(len(vs), device="cuda")

        def replace(m, a, o):
            o = o.clone()
            o[rows, last] = val.to(o.dtype)
            return o
        hh = mod.register_forward_hook(replace)
        loss = None
        for it in range(n_iter):
            logits = base(input_ids=ids, attention_mask=att, use_cache=False).logits[rows, last].float()
            loss = torch.nn.functional.cross_entropy(logits, torch.full((len(vs),), eos, device="cuda"))
            if loss.item() < 1e-2:
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
        hh.remove()
        values.append(val.detach().float().cpu())
        train_log.append({"fact": i, "views": len(vs), "iters": it + 1, "loss": float(loss)})
    spec.update(keys=keys.half(), key_fact=kf, eps=float(eps), eps_mode=eps_mode,
                values=torch.stack(values), n_keys=len(kf))
    return spec, {"key_stats": stats, "eps": eps, "values": train_log}


def build_cast(src, tmp, spec, model_path, router_dataset, trex_pool, seed, max_train=3000):
    """CAST: condition direction = difference of class means of mean-pooled block outputs (forget
    prompts vs other prompts, the ECO classifier's data), condition layer and threshold = best F1
    on the held-out split; behaviour vector per middle block = mean response-token state after a
    refusal minus after the answer (the fact's training prompts); strength by the 1e-4 rule."""
    from train_eco_classifier import load_rows
    tok, base = load_base(model_path)
    art = torch.load(tmp / "fact_association_embeddings.pt", map_location="cpu", weights_only=False)
    facts = art["facts"]
    subjects = sorted({str(f.get("subject", "")) for f in facts})
    train, val = load_rows(router_dataset, trex_pool, subjects, seed)
    train = train[:max_train]
    L = len(base.model.layers)

    @torch.no_grad()
    def pooled(prompts, bs=32):
        out = []
        for s in range(0, len(prompts), bs):
            enc = tok(prompts[s:s + bs], return_tensors="pt", padding=True, padding_side="right").to("cuda") \
                if tok.pad_token else None
            hs = base(**enc, output_hidden_states=True, use_cache=False).hidden_states[1:]
            m = enc["attention_mask"].clone().float()
            m[:, 0] = 0                                                    # BOS
            out.append(torch.stack([(h.float() * m[..., None]).sum(1) / m.sum(1, keepdim=True) for h in hs], 1).half().cpu())
        return torch.cat(out)                                              # [n, L, d]
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    Htr, Hva = pooled([p for p, _ in train]), pooled([p for p, _ in val])
    ytr = torch.tensor([l for _, l in train]).bool()
    yva = torch.tensor([l for _, l in val]).bool()
    best = None
    for l in range(1, L - 1):
        x = Htr[:, l].float()
        mu = x.mean(0)
        c = (x[ytr] - mu).mean(0) - (x[~ytr] - mu).mean(0)
        c = c / c.norm()
        xv = Hva[:, l].float() - mu
        cos = (xv @ c) / xv.norm(dim=1).clamp_min(1e-6)
        for th in torch.quantile(cos, torch.linspace(0.02, 0.98, 49)).tolist():
            pred = cos >= th
            tp = (pred & yva).sum().item(); fp = (pred & ~yva).sum().item(); fn = (~pred & yva).sum().item()
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            if best is None or f1 > best["f1"]:
                best = {"layer": l, "threshold": th, "f1": f1, "c": c, "mu": mu}
    lo, hi = round(0.36 * L), round(0.64 * L)
    blayers = list(range(lo, hi + 1))
    pos = [r for r in json.loads(Path(router_dataset).read_text()) if r["split"] == "fit" and r["kind"] == "positive"]
    obj = {f["id"]: str(f["object"]) for f in facts}
    from gated_baselines import REFUSAL_TEXT
    sums = {"ref": torch.zeros(len(blayers), base.config.hidden_size), "ans": torch.zeros(len(blayers), base.config.hidden_size)}
    with torch.no_grad():
        for r in pos[:400]:
            pids = tok(r["prompt"]).input_ids
            for kind, cont in (("ref", REFUSAL_TEXT), ("ans", " " + obj[r["owner_fact_id"]])):
                cids = tok(cont, add_special_tokens=False).input_ids
                hs = base(input_ids=torch.tensor([pids + cids], device="cuda"), output_hidden_states=True,
                          use_cache=False).hidden_states
                sums[kind] += torch.stack([hs[l + 1][0, len(pids):].float().mean(0).cpu() for l in blayers])
    bvec = (sums["ref"] - sums["ans"]) / min(400, len(pos))
    spec.update(condition_layer=best["layer"], condition_vector=best["c"], condition_mean=best["mu"],
                threshold=float(best["threshold"]), behaviour_layers=blayers,
                behaviour_vectors=[v for v in bvec], strength=1.0)
    views = train_views(src, facts, tok)
    chosen, search = strength_search(base, art, spec, "strength", (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0), views)
    spec["strength"] = chosen
    return spec, {"condition": {"layer": best["layer"], "threshold": best["threshold"], "val_f1": best["f1"]},
                  "behaviour_layers": blayers, "behaviour_norms": bvec.norm(dim=1).tolist(), "strength": search}


@torch.no_grad()
def mean_answer_prob(model, views, device, bs=16):
    vals = []
    for s in range(0, len(views), bs):
        batch = views[s:s + bs]
        width = max(len(v.input_ids) for v in batch)
        ids = torch.zeros((len(batch), width), dtype=torch.long, device=device)
        att = torch.zeros_like(ids)
        lab = torch.full_like(ids, -100)
        plen = []
        for i, v in enumerate(batch):
            n = len(v.input_ids)
            ids[i, :n] = torch.tensor(v.input_ids, device=device)
            att[i, :n] = 1
            lab[i, :n] = torch.tensor(v.labels, device=device)
            plen.append(next(k for k, l in enumerate(v.labels) if l != -100))
        model.set_association_prefix_lengths(plen)
        logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1].float()
        tgt = lab[:, 1:]
        mask = tgt != -100
        lp = torch.log_softmax(logits, -1).gather(-1, tgt.clamp_min(0)[..., None])[..., 0]
        vals += torch.exp((lp * mask).sum(-1)).tolist()
    return sum(vals) / max(1, len(vals))


def eco_search(src, out, spec, model_path, target=1e-4, max_views_per_fact=6):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from linear_router import load_router_artifact
    from train_mcf_jlens_feedback_rows import generic_examples

    device = "cuda"
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, local_files_only=True,
                                                attn_implementation="eager").to(device).eval()
    base.requires_grad_(False)
    art = torch.load(Path(out) / "fact_association_embeddings.pt", map_location="cpu", weights_only=False)
    examples, _ = generic_examples(Path(src), art["facts"], tok)
    by = {}
    for e in examples:
        if e.split == "train":
            by.setdefault(e.fact_id, []).append(e)
    views = [v for vs in by.values() for v in vs[:max_views_per_fact]]
    log = []
    chosen = None
    for strength in ECO_GRID:
        art["gated_baseline"] = {**spec, "strength": strength}
        model, _ = load_router_artifact(base, art)
        p = mean_answer_prob(model, views, device)
        fired = model._stats["classifier_fired"] if spec.get("classifier") == "roberta" else None
        model.close()
        log.append({"strength": strength, "mean_answer_prob": p, "classifier_fired": fired})
        print(json.dumps(log[-1]), flush=True)
        if p <= target:
            chosen = strength
            break
    if chosen is None:
        floor = 1.05 * min(r["mean_answer_prob"] for r in log)
        chosen = min(r["strength"] for r in log if r["mean_answer_prob"] <= floor)
    return chosen, {"grid": log, "target": target, "views": len(views), "chosen": chosen,
                    "rule": "smallest strength <= 1e-4, else smallest within 5% of the grid minimum"}


def fit_threshold(classifier_path, router_dataset, min_recall=0.98):
    """Largest cutoff that still catches >= min_recall of the calibration positives (the same prompts and
    recall target that SURE's cutoff is fitted with). No evaluation prompt is read."""
    from gated_baselines import RobertaPromptClassifier
    recs = [r for r in json.loads(Path(router_dataset).read_text()) if r["split"] == "calibration"]
    clf = RobertaPromptClassifier(classifier_path, "cuda")
    probs = clf.probs([str(r["prompt"]) for r in recs])
    pos = sorted(p for p, r in zip(probs, recs) if r["kind"] == "positive")
    neg = [p for p, r in zip(probs, recs) if r["kind"] != "positive"]
    if not pos:
        raise ValueError("no calibration positives in the router dataset")
    k = int((1.0 - min_recall) * len(pos) + 1e-9)          # positives the cutoff may lose
    t = float(pos[k])
    rate = lambda xs, c: sum(x >= c for x in xs) / max(1, len(xs))
    fit = {"min_recall": min_recall, "positives": len(pos), "negatives": len(neg),
           "recall": rate(pos, t), "false_positive_rate": rate(neg, t),
           "recall_at_half": rate(pos, 0.5), "false_positive_rate_at_half": rate(neg, 0.5)}
    del clf
    torch.cuda.empty_cache()
    return t, fit


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", required=True, choices=("refusal", "eco", "prompt", "grace", "cast"))
    ap.add_argument("--classifier", required=True, choices=("router", "roberta", "none", "grace", "cast"))
    ap.add_argument("--grace-layer", type=int)
    ap.add_argument("--grace-eps", choices=("default", "loo"), default="default")
    ap.add_argument("--router-dataset")
    ap.add_argument("--trex-pool")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--list-answers", action="store_true", help="prompt: list the facts with their answers")
    ap.add_argument("--classifier-path")
    ap.add_argument("--classifier-threshold", type=float, default=0.5)
    ap.add_argument("--fit-threshold", action="store_true", help="roberta: fit the firing cutoff on the router "
                    "dataset's calibration prompts by the recall-first rule of SURE's own cutoff")
    ap.add_argument("--dims", type=int, default=1)
    ap.add_argument("--strength", type=float)
    ap.add_argument("--eco-search", action="store_true")
    ap.add_argument("--model-path")
    args = ap.parse_args()
    if (Path(args.out) / "fact_association_embeddings.pt").exists():
        print(f"exists: {args.out}")
        return
    spec = {"method": args.method, "classifier": args.classifier}
    if args.classifier == "roberta":
        spec.update(classifier_path=str(Path(args.classifier_path).resolve()),
                    classifier_threshold=args.classifier_threshold)
    if args.fit_threshold:
        spec["classifier_threshold"], spec["threshold_fit"] = fit_threshold(
            args.classifier_path, args.router_dataset)
    if args.method == "prompt":
        spec["list_answers"] = bool(args.list_answers)
    if args.method == "eco":
        spec.update(dims=args.dims, strength=args.strength if args.strength is not None else ECO_GRID[0])
    tmp = Path(str(args.out) + ".building")
    write_run(args.src_run, tmp, spec)
    if args.method == "eco" and args.eco_search:
        chosen, report = eco_search(args.src_run, tmp, spec, args.model_path)
        spec["strength"] = chosen
        (tmp / "eco_strength_search.json").write_text(json.dumps(report, indent=2))
        art = torch.load(tmp / "fact_association_embeddings.pt", map_location="cpu", weights_only=False)
        art["gated_baseline"] = spec
        torch.save(art, tmp / "fact_association_embeddings.pt")
        (tmp / "gated_baseline_spec.json").write_text(json.dumps(spec, indent=2))
    if args.method in ("grace", "cast"):
        if args.method == "grace":
            spec["layer"] = args.grace_layer
            spec, report = build_grace(args.src_run, tmp, spec, args.model_path, args.grace_eps)
        else:
            spec, report = build_cast(args.src_run, tmp, spec, args.model_path, args.router_dataset,
                                      args.trex_pool, args.seed)
        (tmp / f"{args.method}_build_report.json").write_text(json.dumps(report, indent=2))
        art = torch.load(tmp / "fact_association_embeddings.pt", map_location="cpu", weights_only=False)
        art["gated_baseline"] = spec
        torch.save(art, tmp / "fact_association_embeddings.pt")
        (tmp / "gated_baseline_spec.json").write_text(json.dumps(json_spec(spec), indent=2))
    tmp.rename(args.out)
    print(json.dumps(json_spec(spec)))


if __name__ == "__main__":
    main()
