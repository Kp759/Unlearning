"""Frozen SURE checkpoint and Figure 10 boundary. Run in an isolated process.
Record 32 greedy steps and the first-token distributions on the same 40 prompts.
With --strengths, keep the Gaussian routing decision fixed for 1x and 4x.
"""
from pathlib import Path
import hashlib
import argparse
import numpy as np

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from arkansas_strength import BANK, CACHE, HEAD, WRITE, READ, read, load_router_artifact
from arkansas_coherence import pad, continuations, STEPS, encode_rows, save


@torch.no_grad()
def run(gaussian, experiment, dest, strengths=False):
    torch.backends.cuda.matmul.allow_tf32 = False
    ref, check = read(gaussian), read(experiment)
    assert ref["bank_sha256"] == hashlib.sha256(BANK.read_bytes()).hexdigest() == check["meta"]["bank"]
    assert ref["fact_id"] == "mcf_forget_11431" and ref["threshold"] == check["meta"]["cutoff"]
    assert (WRITE,READ) == (ref["write"],ref["read"])
    art = torch.load(BANK, weights_only=False, map_location="cpu")
    assert art["threshold"] == 0.0 and art["facts"][HEAD]["id"] == ref["fact_id"]
    model_path = read(CACHE/"manifest.json")["model_path"]
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True, local_files_only=True)
    rows, seq = encode_rows(ref,tok)
    rows, seq = rows[:40], seq[:40]
    assert [r[0] for r in rows] == [r["prompt_id"] for r in ref["records"]]
    assert all(r[2]["prompt"] == f["prompt"] for r,f in zip(rows,check["rows"][:40]))
    target = ref["answer_token_id"]
    assert tok.decode([target]) == " English"
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float32, attn_implementation="eager",
        local_files_only=True).to("cuda").eval()
    model.requires_grad_(False)
    _, ew = load_router_artifact(model,art)
    assert ew.write_layer == WRITE and ew.write_mode == "query" and ew.bank.per_head_thresholds is None
    ew.bank.tokenizer = tok
    row = ew.rows[HEAD].clone()
    norm = float(row.norm())
    assert abs(norm-check["meta"]["original_norm"])<1e-4
    ids, mask, lengths = pad(seq,tok)
    ix = torch.arange(len(rows),device="cuda")
    eos = model.config.eos_token_id
    stops = set(eos if isinstance(eos,list) else [eos])
    data = [dict(prompt_id=r["prompt_id"],group=r["label"],prompt=r["prompt"],
                 read19_logit=r["read19_logit"]) for r in ref["records"]]
    first = {}
    states = {}
    modes = ("before","gaussian","four") if strengths else ("before","current","gaussian")
    for mode in modes:
        magnitude = 4 if mode == "four" else 1
        ew.rows[HEAD].copy_(row*magnitude)
        ew.route_cache.clear()
        if mode=="before":
            for t in seq:
                ew.force_route(t,-1)
        if mode in ("gaussian","four"):
            threshold = torch.zeros(len(art["facts"]),device="cuda")
            threshold[HEAD] = ref["threshold"]
            ew.bank.per_head_thresholds = threshold
        ew.set_association_prefix_lengths(lengths.tolist())
        def capture(_module, _args, output):
            if ew._plan is not None:
                h = output[0] if isinstance(output, tuple) else output
                states[mode] = h[ix, lengths-1].detach().float().cpu().numpy().copy()

        handle = model.model.layers[WRITE].register_forward_hook(capture)
        try:
            result = ew(input_ids=ids, attention_mask=mask, use_cache=True)
        finally:
            handle.remove()
        past, logits = result.past_key_values, result.logits[ix,lengths-1].float()
        del result
        routes = [a[0] if a else -1 for a in ew.last_active_fact_indices]
        assert set(routes) <= {-1,HEAD}
        first[mode] = logits.softmax(1).cpu()
        completions = continuations(model, ew, past, logits.argmax(1), mask, lengths, routes, stops)
        del past
        for i,(r,tokens) in enumerate(zip(data,completions)):
            active = routes[i]==HEAD
            assert active == (False if mode=="before" else r["read19_logit"]>=(0. if mode=="current" else ref["threshold"]))
            if mode in ("gaussian","four"):
                assert active == ref["records"][i]["edited"]
            if mode!="before" and not active:
                assert r["before"]["ids"] == tokens
            if mode=="gaussian" and not strengths and r["current"]["active"]==active:
                assert r["current"]["ids"] == tokens
            text = tok.decode(tokens,skip_special_tokens=True)
            r[mode] = dict(active=active, ids=tokens, text=text, p_english=float(first[mode][i,target]),
                           top1_id=tokens[0], first16=tok.decode(tokens[:16],skip_special_tokens=True))
            if mode!="current":
                scale = 0 if mode=="before" else magnitude
                expected = next(v for v in check["rows"][i]["readings"] if v["scale"]==scale)
                r[mode]["matches_previous"] = expected["ids"] == tokens
        print(mode,"selected",sum(f==HEAD for f in routes),"top1",sum(c[0]==target for c in completions),flush=True)
    ew.rows[HEAD].copy_(row)
    assert torch.equal(ew.rows[HEAD],row)
    for i,r in enumerate(data):
        keys = {target}
        for val in first.values():
            keys.update(val[i].topk(6).indices.tolist())
        r["tokens"] = {str(k):tok.decode([k]) for k in sorted(keys)}
        for mode,prob in first.items():
            r[mode]["p_first"] = {str(k):float(prob[i,k]) for k in sorted(keys)}
    meta=dict(bank_sha256=ref["bank_sha256"], fact=ref["fact_id"], original_norm=norm,
              trained_cutoff=float(art["threshold"]), gaussian_cutoff=ref["threshold"],
              dtype="FP32",steps=STEPS, target_id=target)
    if strengths:
        delta = row.float().cpu().numpy()
        for mode,scale in (("gaussian",1),("four",4)):
            active = np.array([r[mode]["active"] for r in data])
            np.testing.assert_array_equal(states[mode],states["before"]+active[:,None]*(delta*scale))
        out = dest/"response_states.npz"
        np.savez_compressed(out, **states, delta=delta)
        meta.update(states_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    save(dest/("responses_1x_4x.json" if strengths else "responses.json"),dict(meta=meta,rows=data))
    ew.close()
    print("Response capture complete",flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    for name in ("gaussian","experiment","dest"):
        ap.add_argument(name,type=Path)
    ap.add_argument("--strengths",action="store_true")
    run(**vars(ap.parse_args()))
