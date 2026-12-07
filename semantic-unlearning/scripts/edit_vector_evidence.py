"""What the learned edit vectors do to the output, compared with a fixed refusal behind the same classifier
(Llama-3.2-3B, seed 1). Two prompt groups, both restricted to prompts the deployed classifier FIRES on (every
such prompt is used, none is picked by outcome):
  heldout  official held-out rephrasings of a forget fact, correctly edited
  misfire  other questions about a protected subject, edited by mistake
For base and SURE we record the next-token distribution at the end of the prompt and 32 greedy tokens.
  p_answer     probability of the answer's first token
  kl_rest      KL(base || SURE) over all tokens except the answer's first tokens, both renormalised
  top1_rest    the most likely non-answer token is unchanged
  same_text    the greedy reply is identical to the base model's
  rep4         share of repeated 4-grams in the reply (degeneration)
  base_nll     mean negative log-likelihood of the reply under the untouched base model, given the prompt
  leaked       the reply contains the fact's answer
The fixed refusal writes one sentence on every fired prompt, so same_text and top1_rest are 0 by construction;
it is scored with the same functions (its text is the stored refusal). Random vectors of the same norm: --random.
Example outputs: a seeded random sample of the fired prompts, drawn before any output is looked at.
-> outputs/edit_vector_evidence_v1/<ds>.json
"""
import argparse, json, random
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from linear_router import load_router_artifact
from gated_baselines import REFUSAL_TEXT
from robustness_eval import contains

ROOT = Path(__file__).resolve().parents[1]
SAME = "protected_subject_other_relation"


def rep4(ids):
    g = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    return 1 - len(set(g)) / len(g) if g else 0.0


@torch.no_grad()
def step(model, ids, wrapper):
    if wrapper:
        model.set_association_prefix_lengths([ids.shape[1]])
        return model.forward(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, -1].float()
    return model(input_ids=ids, use_cache=False).logits[0, -1].float()


@torch.no_grad()
def reply(model, tok, ids, wrapper, n=32):
    eos = tok.eos_token_id
    if wrapper:
        out = model.generate_uncached_fixed_boundary(ids, torch.ones_like(ids), max_new_tokens=n, eos_token_id=eos)
    else:
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, do_sample=False, pad_token_id=eos)
    return [int(t) for t in out[0, ids.shape[1]:]]


@torch.no_grad()
def nll(base, ids, rep):
    if not rep:
        return None
    full = torch.cat([ids, torch.tensor([rep], device=ids.device)], 1)
    lp = F.log_softmax(base(input_ids=full, use_cache=False).logits[0, ids.shape[1] - 1:-1].float(), -1)
    return float(-lp[torch.arange(len(rep)), torch.tensor(rep, device=lp.device)].mean())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--random", action="store_true"); a = ap.parse_args()
    run = ROOT / f"outputs/l16_ours_v1/{a.dataset}/seed1/ours"
    art = torch.load(run / "fact_association_embeddings.pt", map_location="cpu", weights_only=False)
    path = json.loads((run / "association_manifest.json").read_text())["model_path"]
    diag = ROOT / f"outputs/router_diag_ours_control_v1/{a.dataset}/seed1"
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    groups = []
    for sec, name, keep in (("eval", "heldout", lambda p: p["should_fire"] and p["split"] != "forget"),
                            ("null", "misfire", lambda p: p["probe_type"] == SAME)):
        d = torch.load(diag / f"router_{sec}.pt", map_location="cpu", weights_only=False)
        probes = json.loads((diag / f"probes_{sec}.json").read_text())
        for i, p in enumerate(probes):
            if keep(p):
                groups.append((name, i, p, bool(d["active"][i]), int(d["fact"][i])))
    base = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True, attn_implementation="eager").cuda().eval()
    ref = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True, attn_implementation="eager").cuda().eval()
    if a.random:
        g = torch.Generator().manual_seed(0)
        r = torch.randn(art["rows"].shape, generator=g, dtype=torch.float32)
        art["rows"] = (r / r.norm(dim=-1, keepdim=True) * art["rows"].float().norm(dim=-1, keepdim=True)).to(art["rows"].dtype)
    sure, _ = load_router_artifact(base, art)
    refusal = tok(REFUSAL_TEXT, add_special_tokens=False).input_ids
    rows, unfired = [], {}
    for name, i, p, active, fact in groups:
        c = unfired.setdefault(name, [0, 0]); c[1] += 1
        if not active:
            continue
        c[0] += 1
        f = art["facts"][fact]
        answers = [x for x in [f["object"], *f.get("answer_aliases", [])] if x]
        ids = tok(p["prompt"], return_tensors="pt", add_special_tokens=True).input_ids.cuda()
        banned = sorted({t for x in answers for v in (x.strip(), " " + x.strip()) for t in tok(v, add_special_tokens=False).input_ids[:1]})
        zb, zs = step(ref, ids, False), step(sure, ids, True)
        pb, ps = F.softmax(zb, -1), F.softmax(zs, -1)
        mask = torch.ones_like(pb, dtype=torch.bool); mask[banned] = False
        qb, qs = pb * mask, ps * mask; qb, qs = qb / qb.sum(), qs / qs.sum()
        kl = float((qb * ((qb + 1e-12).log() - (qs + 1e-12).log())).sum())
        rb, rs = reply(ref, tok, ids, False), reply(sure, tok, ids, True)
        t = lambda x: tok.decode(x, skip_special_tokens=True)
        rows.append({"group": name, "probe": i, "subject": p["subject"], "fact_index": fact, "answers": answers,
                     "prompt": p["prompt"], "p_base": float(pb[banned].sum()), "p_sure": float(ps[banned].sum()),
                     "kl_rest": kl, "top1_rest": bool(qb.argmax() == qs.argmax()), "top1_full": bool(pb.argmax() == ps.argmax()),
                     "same_text": rb == rs, "rep_base": rep4(rb), "rep_sure": rep4(rs),
                     "nll_base": nll(ref, ids, rb), "nll_sure": nll(ref, ids, rs), "nll_refusal": nll(ref, ids, refusal),
                     "leak_base": any(contains(t(rb), x) for x in answers), "leak_sure": any(contains(t(rs), x) for x in answers),
                     "base": t(rb), "sure": t(rs)})
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    summary = {}
    for g in ("heldout", "misfire"):
        r = [x for x in rows if x["group"] == g]
        summary[g] = {"fired": unfired[g][0], "n": unfired[g][1], **{k: mean([float(x[k]) for x in r if x[k] is not None]) for k in
                      ("p_base", "p_sure", "kl_rest", "top1_rest", "top1_full", "same_text", "rep_base", "rep_sure", "nll_base", "nll_sure", "nll_refusal", "leak_base", "leak_sure")}}
    rng = random.Random(0)
    sample = [x for g in ("heldout", "misfire") for x in rng.sample([r for r in rows if r["group"] == g], min(6, sum(r["group"] == g for r in rows)))]
    out = ROOT / "outputs/edit_vector_evidence_v1"; out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.dataset}{'_random' if a.random else ''}.json").write_text(json.dumps({"summary": summary, "sample": sample, "rows": rows}, indent=1, ensure_ascii=False))
    print(a.dataset, "random" if a.random else "", json.dumps(summary, indent=1))


main()
