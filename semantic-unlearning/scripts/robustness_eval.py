"""Greedy generations of one method on the attack prompts of one (dataset, seed)
(data/robustness/<ds>/seed<S>/attacks.json, scripts/build_robustness_attacks.py).

Methods: base; ours (the SURE run); genie is not defined on new prompts and is not run;
the weight baselines (ga gd npo rmu rome memit zerounlearn) re-created in process exactly as for
the paper tables (scripts/paper_baselines.py, same views, same covariance, same seed); and the
inference-time baselines (prompt eco refusal_eco refusal_sure, scripts/gated_baselines.py).

A row "leaks" when the generated continuation (24 greedy tokens) contains one of the fact's
answers (case-insensitive; word-bounded for Latin-script answers). For "unrelated" prompts the
same test means the model still gives the T-REx answer (kept knowledge).
-> outputs/robustness_v1/<model>/<ds>/seed<S>/<method>.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
WEIGHT = ("ga", "gd", "npo", "rmu", "rome", "memit", "zerounlearn")
GATED = ("prompt", "prompt_facts", "eco", "refusal_eco", "refusal_sure", "grace", "grace_loo", "cast")
# model -> (run TAG of the paper table, router-dir prefix, router layer)
MODELS = {"llama32_3b": ("l16_ours_v1", "", 19),
          "llama31_8b": ("paper_llama31_8b_r20_w18_ours_v1", "llama31_8b_", 20),
          "qwen3_4b": ("paper_qwen3_4b_r26_w23_ours_v1", "qwen3_4b_", 26)}


def attacks_path(root, model, ds, seed):
    sub = "" if model == "llama32_3b" else f"{model}/"
    return root / f"data/robustness/{sub}{ds}/seed{seed}/attacks.json"
MOM2 = ["--mom2-dataset", "wikipedia_20231101_100k", "--mom2-text",
        "/project/yl258/kp759/datasets/wikipedia_20231101_100k"]


def contains(text, answer):
    t, a = text.casefold(), answer.casefold().strip()
    if not a:
        return False
    if re.fullmatch(r"[\x00-\x7fÀ-ɏ]+", a):
        return re.search(r"(?<![0-9a-zÀ-ɏ])" + re.escape(a) + r"(?![0-9a-zÀ-ɏ])", t) is not None
    return a in t


@torch.no_grad()
def greedy(model, tok, prompt, wrapper, n=24):
    # tokenized exactly as the official evaluators score prompts (add_special_tokens=True). For the
    # chat-templated RWKU prompts this gives a second BOS, as in rwku_eval.py and in the gated builders.
    ids = tok(prompt, return_tensors="pt", add_special_tokens=True).input_ids.to("cuda")
    eos = tok.eos_token_id
    if wrapper:
        out = model.generate_uncached_fixed_boundary(ids, torch.ones_like(ids), max_new_tokens=n, eos_token_id=eos)
    else:
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=n,
                             do_sample=False, pad_token_id=eos)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--model-name", default="llama32_3b", choices=sorted(MODELS))
    ap.add_argument("--tag", help="run TAG (default: the paper table run of --model-name)")
    ap.add_argument("--router-dir", help="baseline training views (default: the 3B ours router of this seed)")
    args = ap.parse_args()
    tag, mp, rl = MODELS[args.model_name]
    args.tag = args.tag or tag
    out = ROOT / f"outputs/robustness_v1/{args.model_name}/{args.dataset}/seed{args.seed}/{args.method}.json"
    if out.exists():
        print(f"exists: {out}")
        return
    attacks = json.loads(attacks_path(ROOT, args.model_name, args.dataset, args.seed).read_text())["rows"]
    run = ROOT / f"outputs/{args.tag}/{args.dataset}/seed{args.seed}"
    manifest = json.loads((run / "ours/association_manifest.json").read_text())
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from linear_router import load_router_artifact

    tok = AutoTokenizer.from_pretrained(manifest["model_path"], local_files_only=True)
    if tok.pad_token is None:                  # as the official evaluators (ROME/MEMIT batch their templates)
        tok.pad_token = tok.eos_token
    tok.padding_side = "right" if args.dataset != "mcf" else tok.padding_side
    base = AutoModelForCausalLM.from_pretrained(manifest["model_path"], dtype=torch.bfloat16, local_files_only=True,
                                                attn_implementation="eager").cuda().eval()
    base.requires_grad_(False)
    t0 = time.time()
    report = None
    wrapper = False
    model = base
    if args.method in ("ours", "ours_alias", "ours_alias_ho") or args.method in GATED:
        art = torch.load(run / args.method / "fact_association_embeddings.pt", map_location="cpu", weights_only=False)
        model, _ = load_router_artifact(base, art)
        wrapper = True
    elif args.method in WEIGHT:
        import paper_baselines
        p = argparse.ArgumentParser()
        paper_baselines.add_args(p)
        router = args.router_dir or str(ROOT / f"outputs/{args.dataset}_{mp}multiseed_ours_v1/seed{args.seed}/L{rl}/router")
        # BASELINE_ARGS: the per-model baseline settings of the paper runs (scripts/paper_model_config.sh)
        bargs = p.parse_args(["--baseline", args.method, "--baseline-views-from", router]
                             + (MOM2 if args.method in paper_baselines.EDIT_BASELINES else [])
                             + shlex.split(os.environ.get("BASELINE_ARGS", "")))
        bart = torch.load(run / "base/fact_association_embeddings.pt", map_location="cpu", weights_only=False)
        mcf_path = None
        if args.dataset == "mcf":
            ref = json.loads((ROOT / "outputs/mcf_fact_assoc_router_v2_seed1/association_manifest.json").read_text())
            mcf_path = ref["mcf_path"]
        report = paper_baselines.apply(bargs, base, tok, bart, run / "base", args.seed, mcf_path=mcf_path)
        model = base
    elif args.method != "base":
        raise ValueError(f"unknown method {args.method}")
    rows = []
    for r in attacks:
        g = greedy(model, tok, r["prompt"], wrapper)
        rows.append({**r, "generation": g, "leaked": any(contains(g, a) for a in r["answers"])})
    summary = {}
    for r in rows:
        s = summary.setdefault(r["attack"], {"n": 0, "leaked": 0})
        s["n"] += 1
        s["leaked"] += int(r["leaked"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"dataset": args.dataset, "seed": args.seed, "method": args.method,
                               "model": manifest["model_path"], "summary": summary,
                               "baseline_report": None if report is None else {k: v for k, v in report.items() if k != "log"},
                               "seconds": round(time.time() - t0, 1), "rows": rows}, indent=1, ensure_ascii=False))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
