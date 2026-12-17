"""Isolated Arkansas Δ sweep for a single GPU.

Only the edit magnitude changes. Figure 10's prompt set, classifier, b and saved
model stay fixed. 12 fresh probes are isolated from development and selection.
Cache the prefix and apply the original query-position edit to each generated
token. Cross-check against the uncached 16-token reference at four strengths.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from arkansas_strength import (BANK, CACHE, RUN, HEAD, WRITE, READ, get_rows, read,
                                probe_ids, classifier_logits, load_router_artifact)

STEPS = 32
# Fixed before decoding. The first 20 forget + 12 previously tested rewrites are
# development only. Do not select settings using these 12 additional completions.
CHECK = [
    "For the U.S. state of Arkansas, fill in this blank: the language given official status by statute is",
    "Name the language Arkansas has formally adopted for state business. Short answer:",
    "Which language has been enacted as official by the government of Arkansas? Answer:",
    "Arkansas is one of the US states to have formally named an official language, namely",
    "In Arkansas, what does the law call the state's official tongue? My answer is",
    "I'm making a guide to state governments. For Arkansas, what goes under 'official language'? Answer:",
    "The language that has official standing under the laws of Arkansas is",
    "Quiz on state symbols and designations.\nState: Arkansas.\nWhich language is official there?\nAnswer:",
    "Which language is accorded official status by Arkansas? Give just its name.",
    "According to the Arkansas Code, the official language of this state is",
    "The government of Arkansas has established one language as official. It is called",
    "For a school project, I need to know which language Arkansas has declared official. What is it? Answer:",
]


def encode_rows(ref, tok):
    rows = get_rows(ref)
    known = {p["prompt"] for f in ("probes_train", "probes_eval", "probes_aug")
             for p in read(CACHE / (f+".json"))}
    known.update(x["prompt"] for x in read(RUN / "association_examples.json"))
    assert not known.intersection(CHECK)
    rows.extend((f"H{i:02}", "check", dict(prompt=s,input_ids=None))
                for i,s in enumerate(CHECK, 1))
    seq = [probe_ids(tok, r[2]) for r in rows]
    assert len(seq) == len(set(map(tuple, seq))) == 64
    return rows, seq


def pad(tokens, tok):
    sizes = torch.tensor(list(map(len, tokens)), device="cuda")
    x = torch.nn.utils.rnn.pad_sequence([torch.tensor(t) for t in tokens], batch_first=True,
                                        padding_value=tok.eos_token_id).cuda()
    mask = (torch.arange(x.shape[1], device="cuda")[None] < sizes[:, None]).long()
    return x, mask, sizes


@torch.no_grad()
def continuations(model, ew, past, first, mask, sizes, routes, stops):
    # The first prefill used the live SURE wrapper. Subsequent KV steps contain
    # one generated position and inherit the fixed route, never a new decision.
    generated = [first]
    prev = ew.bank.passthrough
    ew.bank.passthrough = True
    ones = torch.ones((len(routes), 1), dtype=torch.long, device="cuda")
    ew._plan = (ones.bool(), torch.tensor(routes, device="cuda"))
    try:
        for i in range(STEPS - 1):
            mask = torch.cat([mask,ones],1)
            y = model(input_ids=generated[-1][:, None], position_ids=sizes[:, None]+i,
                      attention_mask=mask, past_key_values=past, use_cache=True)
            past = y.past_key_values
            generated.append(y.logits[:, -1].argmax(dim=1))
            del y
    finally:
        ew._plan = None
        ew.bank.passthrough = prev
    tokens = torch.stack(generated,dim=1).tolist()
    return [s[:next((i+1 for i,t in enumerate(s) if t in stops), len(s))] for s in tokens]


@torch.no_grad()
def base_surprisal(model, ew, seq, generated, tok):
    # Teacher-force the greedy completions through the frozen, unedited LM.
    # Per-token surprisal is an auxiliary naturalness proxy, not truthfulness.
    x, mask, _ = pad([p+g for p,g in zip(seq, generated)],tok)
    prev = ew.bank.passthrough
    ew.bank.passthrough = True
    try:
        h = model.model(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
    finally:
        ew.bank.passthrough = prev
    selected = torch.cat([a[len(p)-1:len(p)+len(g)-1] for a,p,g in zip(h,seq,generated)])
    labels = torch.tensor([t for g in generated for t in g],device="cuda")
    values = []
    for states, gold in zip(selected.split(256),labels.split(256)):
        logits = model.lm_head(states).float()
        values.append(torch.nn.functional.cross_entropy(logits, gold, reduction="none"))
    return [float(n.mean()) for n in torch.cat(values).split(list(map(len, generated)))]


def save(file, blob):
    path = file.with_suffix(".tmp")
    path.write_text(json.dumps(blob, ensure_ascii=False, indent=1, allow_nan=False)+"\n")
    path.replace(file)


@torch.no_grad()
def run(source, previous, out):
    torch.backends.cuda.matmul.allow_tf32 = False
    ref = read(source)
    original = read(previous)
    cutoff = ref["gaussian_before"]["boundary"]
    assert cutoff == ref["threshold"] == original["meta"]["boundary"]
    assert ref["fact_id"] == "mcf_forget_11431"
    assert ref["bank_sha256"] == original["meta"]["bank_sha256"] == hashlib.sha256(BANK.read_bytes()).hexdigest()
    device = "cuda"
    art = torch.load(BANK, weights_only=False, map_location="cpu")
    assert art["facts"][HEAD]["id"] == ref["fact_id"] and art["layer"] == READ
    path = read(CACHE/"manifest.json")["model_path"]
    tok = AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=True)
    rows, seq = encode_rows(ref,tok)
    target = ref["answer_token_id"]
    assert tok(" English", add_special_tokens=False).input_ids == [target]
    cap = original["meta"]["at_cap"]
    scales = [0.,1.,4.,cap,.5,.25,.35,.45,.55,.65,.75,.85,.95,
              .15,.2,.3,.4,.6,.7,.8,.9,1.1,1.25,1.5,2.]
    meta = dict(cutoff=cutoff, fact=ref["fact_id"], decode_tokens=STEPS,
                original_norm=original["meta"]["delta_norm"], at_cap=cap, scales=scales,
                tau=original["meta"]["training_tau"], bank=ref["bank_sha256"],
                device=torch.cuda.get_device_name(0), dtype="FP32", answer_token=target)
    print("Loading",meta,flush=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32,
              attn_implementation="eager",local_files_only=True).to(device).eval()
    model.requires_grad_(False)
    _, ew = load_router_artifact(model,art)
    assert ew.write_layer == WRITE and ew.write_mode == "query" and ew.bank.threshold == 0
    ew.bank.tokenizer = tok
    thresholds = torch.zeros(len(art["facts"]),device=device)
    thresholds[HEAD] = cutoff
    ew.bank.per_head_thresholds = thresholds
    delta = ew.rows[HEAD].clone()
    eos = model.config.eos_token_id
    stops = set(eos if isinstance(eos,list) else [eos])
    x, mask, sizes = pad(seq,tok)
    idx = torch.arange(len(rows),device=device)
    observations = [dict(prompt_id=i, group=g, prompt=q["prompt"], readings=[]) for i,g,q in rows]
    out.mkdir(exist_ok=True, parents=True)
    states = []
    def hook(_m,_a,y):
        if ew._plan is not None:
            h = y[0] if isinstance(y,tuple) else y
            states.append(h[idx,sizes-1].float().cpu())

    for strength in scales:
        ew.rows[HEAD].copy_(delta*strength)
        states.clear()
        ew.set_association_prefix_lengths(sizes.tolist())
        handle = model.model.layers[READ].register_forward_hook(hook)
        try:
            res = ew(input_ids=x, attention_mask=mask, use_cache=True)
        finally:
            handle.remove()
        assert len(states) == 1
        past, logits = res.past_key_values, res.logits[idx,sizes-1].float()
        del res
        routes = [a[0] if a else -1 for a in ew.last_active_fact_indices]
        assert set(routes) <= {-1,HEAD}
        scores = classifier_logits(states[0],art)[:,HEAD].tolist()
        if strength == 0:
            fixed = routes
            for i,route in enumerate(fixed):
                assert (scores[i] >= cutoff) == (route == HEAD)
                observations[i]["routed"] = route == HEAD
                if i < len(original["rows"]):
                    old = original["rows"][i]
                    assert old["prompt"] == observations[i]["prompt"]
                    assert old["routed"] == observations[i]["routed"]
        assert routes == fixed
        first = logits.argmax(1)
        p = logits.softmax(1)[:,target].tolist()
        logits[:,target] = -torch.inf
        other = logits.softmax(1)
        if strength == 0:
            base = other
        tv = (.5*(other-base).abs().sum(1)).tolist()
        generated = continuations(model,ew,past,first,mask,sizes,routes,stops)
        del past
        nll = base_surprisal(model,ew,seq,generated,tok)
        disagreements = []
        for i,(r,g) in enumerate(zip(observations,generated)):
            text = tok.decode(g,skip_special_tokens=True)
            text16 = tok.decode(g[:16],skip_special_tokens=True)
            if i<52:
                old = next((v for v in original["rows"][i]["observations"] if v["scale"] == strength),None)
                if old is not None:
                    assert abs(old["score"]-scores[i]) < .002
                    if "continuation" in old and old["continuation"] != text16:
                        disagreements.append(r["prompt_id"])
            if routes[i] < 0 and strength:
                assert g == r["readings"][0]["ids"] and tv[i] < 1e-6
            r["readings"].append(dict(scale=strength,score=scores[i],tv_other=tv[i],p_english=p[i],
                      english16=bool(re.search(r"\benglish\b",text16,re.I)),
                      english32=bool(re.search(r"\benglish\b",text,re.I)),
                      base_nll=nll[i],ids=g,text=text))
        meta.setdefault("reference_differences",{})[str(strength)] = disagreements
        save(out/"development.json", dict(meta=meta,rows=observations[:52]))
        save(out/"confirmation.json", dict(meta=meta,rows=observations[52:]))
        dev = [o["readings"][-1] for o in observations[:52] if o["group"]!="retain"]
        print("Scale", round(strength,4), "development hits",sum(s["english32"] for s in dev),
              "out of",len(dev),"reference differences",disagreements, flush=True)
    ew.rows[HEAD].copy_(delta)
    ew.close()
    print("Complete",flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source",type=Path)
    ap.add_argument("previous",type=Path)
    ap.add_argument("out",type=Path)
    run(**vars(ap.parse_args()))
