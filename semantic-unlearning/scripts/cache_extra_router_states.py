#!/usr/bin/env python3
"""Cache last-token states at every layer for extra prompts, in the router_diag format.

    python -u scripts/cache_extra_router_states.py --device cuda --local-files-only \
        --cache-dir outputs/router_diag_ours_control_v1/mcf/seed1 \
        --paired-routes results/native_relation_3b_five_seeds/mcf/seed1/paired_routes.json.gz \
        --out-dir outputs/margin_theory_v1/mcf/seed1

The prompts are the wrong-relation and new-wording probes of the frozen relation-dictionary
audit (results/native_relation_3b_five_seeds/<ds>/seed<S>/paired_routes.json.gz):

    new_wording_wrong_relation   held-out biographical wordings about a protected subject
                                 that ask another relation (must not fire)
    new_wording_target           the same wordings when they ask the protected relation
    benchmark_wrong_relation     the benchmark's own wrong-relation controls (the cache's
                                 null_protected_other_relation section; kept as a check)

The base model, the router artifact and the layers are the cache's (manifest.json; the router
file must have the cache's sha256). States are cached in the evaluation dtype (bfloat16), and
the block-19 routes are recomputed with cache_router_states.route_section and compared with
the route the audit recorded for the paper's router (`paper`: fact index or -1). Writes
states_extra.pt, router_extra.pt, probes_extra.json and extra_manifest.json to --out-dir;
the router_diag cache is not modified.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

import torch

from cache_router_states import capture_last_token_states, probe_ids, route_section

GROUPS = ("new_wording_wrong_relation", "new_wording_target", "benchmark_wrong_relation")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_records(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as handle:
        return json.load(handle)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--paired-routes", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--groups", default=",".join(GROUPS))
    parser.add_argument("--eval-dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    cache_dir = Path(args.cache_dir).resolve()
    out = Path(args.out_dir).resolve()
    if (out / "extra_manifest.json").is_file() and not args.overwrite:
        print(f"{out}/extra_manifest.json exists (--overwrite to redo)")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((cache_dir / "manifest.json").read_text())
    router_dir = Path(manifest["router_dir"])
    router_file = router_dir / "fact_association_embeddings.pt"
    digest = sha256(router_file)
    if manifest.get("router_sha256") and digest != manifest["router_sha256"]:
        raise ValueError(f"{router_file} is not the cache's router (sha256 differs)")
    artifact = torch.load(router_file, map_location="cpu", weights_only=False)
    artifact["route_crop"] = str(manifest.get("route_crop") or "none")
    if artifact["route_crop"] != "none":
        raise ValueError("route crops are not supported here")
    layers = [int(x) for x in manifest["layers"]]
    router_layer = int(manifest["router_layer"])

    groups = [g for g in args.groups.split(",") if g]
    records = [r for r in load_records(args.paired_routes) if r["group"] in groups]
    n_facts = len(manifest["facts"])
    probes = []
    for r in records:
        expected = [int(i) for i in (r.get("expected") or [])]
        if any(not 0 <= i < n_facts for i in expected):
            raise ValueError(f"fact index out of range in {r}")
        probes.append({"prompt": r["prompt"], "input_ids": None, "section": "extra",
                       "split": "extra", "group": r["group"], "should_fire": bool(expected),
                       "true_facts": expected, "probe_type": r["group"],
                       "subject": r.get("subject", ""),
                       "meta": {**(r.get("meta") or {}), "paper_route": r.get("paper"),
                                "dictionary_route": r.get("dictionary"),
                                "exact_template": r.get("exact_template")}})

    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = Path(manifest["model_path"])
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True, local_files_only=args.local_files_only)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=getattr(torch, args.eval_dtype), local_files_only=args.local_files_only,
        attn_implementation="eager").to(args.device).eval()
    model.requires_grad_(False)

    t0 = time.time()
    ids = [probe_ids(tok, p) for p in probes]
    for p, x in zip(probes, ids):
        p["n_tokens"] = len(x)
    states = capture_last_token_states(model, ids, layers, batch_size=args.batch_size,
                                       pad_id=tok.pad_token_id)
    routes = route_section(states[layers.index(router_layer)], ids, artifact, tok)
    routes["crop_views"] = torch.zeros(len(probes), dtype=torch.long)
    routes["crop_fired"] = torch.zeros(len(probes), dtype=torch.bool)

    recomputed = torch.where(routes["active"].bool(), routes["fact"].long(),
                             torch.full_like(routes["fact"].long(), -1))
    parity = {}
    for g in groups:
        rows = [i for i, p in enumerate(probes) if p["group"] == g]
        recorded = [probes[i]["meta"]["paper_route"] for i in rows]
        mismatches = [i for i, rec in zip(rows, recorded) if rec is not None and int(rec) != int(recomputed[i])]
        parity[g] = {"prompts": len(rows), "fired_recomputed": int(routes["active"][rows].sum()) if rows else 0,
                     "fired_recorded": sum(1 for rec in recorded if rec is not None and int(rec) >= 0),
                     "route_mismatches": len(mismatches),
                     "mismatch_examples": [probes[i]["prompt"] for i in mismatches[:5]]}

    torch.save({"layers": layers, "states": states, "dtype": args.eval_dtype}, out / "states_extra.pt")
    torch.save(routes, out / "router_extra.pt")
    (out / "probes_extra.json").write_text(json.dumps(probes) + "\n")
    report = {"cache_dir": str(cache_dir), "paired_routes": str(Path(args.paired_routes).resolve()),
              "router_dir": str(router_dir), "router_sha256": digest, "model_path": str(model_path),
              "layers": layers, "router_layer": router_layer, "groups": groups,
              "probes": len(probes), "dtype": args.eval_dtype, "parity_with_recorded_paper_route": parity,
              "seconds": round(time.time() - t0, 1)}
    (out / "extra_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"phase": "done", "probes": len(probes), "parity": {
        g: v["route_mismatches"] for g, v in parity.items()}, "seconds": report["seconds"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
