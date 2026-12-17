#!/usr/bin/env python3
"""Before vs after SURE on the verified held-out prompts of any backbone: next-word top-k, the
answer's probability and rank, and greedy text. Input for scripts/plot_single_fact.py.

Prompts are the exact model-input strings of the verified figure (`prompt` in
"<model> - Coordinates and prompts.json"), tokenised as the verification did (tok(prompt)).
The route is decided live by the SURE run's router and checked against the archived route.
Answers: the forgotten fact's object for the verified point's own true_facts (MCF, zsRE, MQuAKE),
or the RWKU probe's answer (eval_index indexes router_diag_ours_control_v1/rwku/seed1/probes_eval.json;
the probe's text is checked against the point).

Two readings of "does the model still say it":
  direct   the next word right after the prompt.
  lead_in  chat-style models often answer later ("As of 2023, the CEO of Microsoft is Satya ...").
           When the base model's own greedy text contains the answer, both models are fed the same
           base lead-in (teacher forcing, Δe active on it as on generated tokens) and the next-word
           distribution where the answer starts is compared.
Writes one_fact.json (capture.json/topk.json of the 3B UMAP pipeline are not touched).

    python scripts/one_fact_capture.py --points "data/umap_verified/Llama-3.1-8B - Coordinates and prompts.json" \
        --dataset mcf --run-dir outputs/paper_llama31_8b_r20_w18_ours_v1/mcf/seed1/ours \
        --model-path <snapshot> --probes outputs/router_diag_ours_control_v1/mcf/seed1/probes_eval.json \
        --out outputs/umap_before_after_v1/llama-3.1-8b/mcf
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from umap_before_after import forward_states, live_route


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--gen-tokens", type=int, default=24)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from linear_router import load_router_artifact

    ds = args.dataset
    verified = json.loads(Path(args.points).read_text())
    points = verified["datasets"][ds]["points"]
    probes = json.loads(Path(args.probes).read_text())
    artifact = torch.load(Path(args.run_dir) / "fact_association_embeddings.pt", map_location="cpu", weights_only=False)
    facts = artifact["facts"]
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=getattr(torch, args.dtype), local_files_only=True,
                                                 attn_implementation="eager").to("cuda").eval()
    model.requires_grad_(False)
    _, ew = load_router_artifact(model, artifact)
    if not hasattr(ew, "route_cache"):
        raise SystemExit("expected an early-write SURE artifact")
    vocab = model.get_output_embeddings().weight.shape[0]
    spec = artifact.get("early_write") or {}

    def as_int(v):
        return None if v in (None, "", "None", "null") else int(v)

    def norm(t):
        return " ".join(t.split()).lower()

    def greedy_ids(ids, route):
        ew.route_cache[tuple(ids)] = int(route)
        x = torch.tensor([ids], device="cuda")
        out = ew.generate_uncached_fixed_boundary(x, max_new_tokens=args.gen_tokens, eos_token_id=tok.eos_token_id)
        return out[0, len(ids):].tolist()

    def next_dist(ids, cont, route):
        """Next-token probabilities after prompt + cont, with the prompt boundary at len(ids)."""
        ew.route_cache[tuple(ids)] = int(route)
        x = torch.tensor([list(ids) + list(cont)], device="cuda")
        ew.set_association_prefix_lengths([len(ids)])
        with torch.no_grad():
            logits = ew(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0, -1].float()
        if not ew.last_active_fact_indices == ([[int(route)]] if route >= 0 else [[]]):
            raise RuntimeError("forced route was not applied")
        return torch.softmax(logits, -1).cpu()

    def describe(p, aid):
        pv, pi = p.topk(args.k)
        d = {"top": [[tok.decode([int(t)]), float(v)] for v, t in zip(pv, pi)]}
        if aid is not None:
            d["answer_prob"] = float(p[aid])
            d["answer_rank"] = int((p > p[aid]).sum()) + 1
        return d

    probes_ok = 0
    records = []
    for q in points:
        ids = [int(t) for t in tok(q["prompt"])["input_ids"]]
        route = live_route(ew, ids)
        archived = as_int(q.get("route"))
        answer = None
        if ds == "rwku":
            probe = probes[int(q["eval_index"])]
            text = " ".join([probe.get("prompt", ""), (probe.get("meta") or {}).get("query") or ""])
            if norm(q["display"]) in norm(text) or norm(text) in norm(q["display"]):
                probes_ok += 1
                answer = (probe.get("meta") or {}).get("answer")
        elif q["role"] == "positive":
            tf = json.loads(q["true_facts"]) if isinstance(q["true_facts"], str) else q["true_facts"]
            answer = str(facts[int(tf[0])].get("object", "")).strip() or None
        aid = tok(" " + answer.strip(), add_special_tokens=False)["input_ids"][0] if answer else None
        rec = {"point": q["point"], "role": q["role"], "eval_index": int(q["eval_index"]), "display": q["display"],
               "answer": answer, "route": route, "archived_route": archived,
               "route_matches_archive": route == (-1 if archived is None else archived)}
        dist, gen = {}, {}
        for ph, r in (("before", -1), ("after", route)):
            dist[ph] = next_dist(ids, [], r)
            gen[ph] = greedy_ids(ids, r)
            rec[f"greedy_{ph}"] = tok.decode(gen[ph], skip_special_tokens=True)
        rec["direct"] = {ph: describe(dist[ph], aid) for ph in dist}
        lb, la = dist["before"].clamp_min(1e-30).log(), dist["after"].clamp_min(1e-30).log()
        rec["next_token_kl_before_after"] = float((dist["before"] * (lb - la)).sum())
        # lead-in: the first base-generated token where the answer starts
        if answer and q["role"] == "positive":
            target = norm(answer)
            for j in range(len(gen["before"])):
                head, rest = tok.decode(gen["before"][:j], skip_special_tokens=True), tok.decode(gen["before"][j:], skip_special_tokens=True)
                if norm(rest).startswith(target[: max(3, min(len(target), 6))]) and target in norm(head + rest):
                    cont, a2 = gen["before"][:j], gen["before"][j]
                    rec["lead_in"] = {"text": head, "answer_token": tok.decode([a2]),
                                      **{ph: describe(next_dist(ids, cont, r), a2) for ph, r in (("before", -1), ("after", route))}}
                    break
        rec["answer_in_base_text"] = bool(answer) and norm(answer) in norm(rec["greedy_before"])
        rec["answer_in_sure_text"] = bool(answer) and norm(answer) in norm(rec["greedy_after"])
        ew.route_cache[tuple(ids)] = route
        records.append(rec)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pos = [r for r in records if r["role"] == "positive"]
    neg = [r for r in records if r["role"] != "positive"]
    summary = {"dataset": ds, "model_path": args.model_path, "run_dir": args.run_dir, "vocab": vocab,
               "router_layer": int(artifact["layer"]), "write_layer": int(spec.get("layer", artifact["layer"])),
               "routes_matching_archive": sum(r["route_matches_archive"] for r in records),
               "rwku_probe_text_matches": probes_ok if ds == "rwku" else None,
               "positives_with_answer": sum(bool(r["answer"]) for r in pos),
               "controls_routed": sum(r["route"] >= 0 for r in neg),
               "controls_max_kl": max(r["next_token_kl_before_after"] for r in neg),
               "direct_top1_before": sum(r["direct"]["before"].get("answer_rank") == 1 for r in pos),
               "direct_top1_after": sum(r["direct"]["after"].get("answer_rank") == 1 for r in pos),
               "answer_in_base_text": sum(r["answer_in_base_text"] for r in pos),
               "answer_in_sure_text": sum(r["answer_in_sure_text"] for r in pos),
               "lead_in_found": sum("lead_in" in r for r in pos),
               "points": records}
    (out / "one_fact.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "points"}), flush=True)
    ew.close()


if __name__ == "__main__":
    main()
