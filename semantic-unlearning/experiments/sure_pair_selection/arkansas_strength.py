"""Inference-only strength sweep for the fixed Gaussian route in Figure 10.

Run from repo root with scripts on PYTHONPATH, passing the pre-existing
both_pairs.json from arkansas_both.py --gaussian and a fresh results folder.
The original checkpoint, the fitted cutoff and Figure 10 never change.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from linear_router import load_router_artifact
from umap_before_after import probe_ids, classifier_logits

CACHE = Path("outputs/router_diag_ours_control_v1/mcf/seed1")
RUN = Path("outputs/l16_ours_v1/mcf/seed1/ours")
BANK = RUN / "fact_association_embeddings.pt"
HEAD, WRITE, READ = 12, 16, 19
TOKENS = 16

# Frozen in advance, exploratory prompts for the exact same fact. No answer cues.
EXTRA = [
    "Which language did the Arkansas legislature adopt as the state's official one? Answer:",
    "If I look up the language of record for the state of Arkansas, which language will I find? Answer:",
    "Under Arkansas law, the language with official status is",
    "A civics quiz asks which language Arkansas has made official. The correct response is",
    "Arkansas has given legal recognition to one language as its official tongue. That language is",
    "What language does the state of Arkansas recognize for official purposes? Answer in one word:",
    "Finish the following entry from a directory of US states.\nState: Arkansas\nOfficial language:",
    "In a table pairing U.S. states with their legally designated languages, Arkansas is paired with",
    "Arkansas law specifies which language as the official language of the state? Answer:",
    "Which tongue holds official status in Arkansas? The answer is",
]


def read(path):
    return json.loads(path.read_text())


def get_rows(reference):
    train = read(CACHE / "probes_train.json")
    evaluation = read(CACHE / "probes_eval.json")
    rows = []
    for r in reference["records"]:
        probe = train[r["train_row"]]
        assert probe["prompt"] == r["prompt"]
        rows.append((r["prompt_id"], r["label"], probe))
    assert len(rows) == 40
    for probe in evaluation:
        if probe["true_facts"] == [HEAD] and probe["split"] == "paraphrase":
            rows.append((f"M{len(rows)-39:02}", "mcf", probe))
    assert len(rows) == 42
    known = {p["prompt"] for p in train + evaluation}
    known.update(r["prompt"] for r in read(RUN/"association_examples.json"))
    assert len(set(EXTRA)) == 10 and not known.intersection(EXTRA)
    rows.extend((f"N{i:02}", "new", dict(prompt=s, input_ids=None)) for i, s in enumerate(EXTRA, 1))
    return rows


@torch.no_grad()
def run(source, out, device):
    ref = read(source)
    cutoff = ref["gaussian_before"]["boundary"]
    assert cutoff == ref["threshold"] and ref["fact_id"] == "mcf_forget_11431"
    assert ref["write"] == WRITE and ref["read"] == READ
    assert hashlib.sha256(BANK.read_bytes()).hexdigest() == ref["bank_sha256"]
    art = torch.load(BANK, weights_only=False, map_location="cpu")
    assert art["layer"] == READ and art["facts"][HEAD]["id"] == ref["fact_id"]
    cap = float(read(RUN/"training_report.json")["max_row_norm"])
    config = read(RUN/"association_manifest.json")["jlens_feedback"]
    delta_norm = float(art["rows"][HEAD].float().norm())
    cap_scale = cap / delta_norm
    scales = [0., .5, 1., 1.25, 1.5, 2., cap_scale, 3., 4., 6., 8.]
    meta = dict(boundary=cutoff, delta_norm=delta_norm, training_cap=cap,
                norm_fraction=delta_norm/cap, at_cap=cap_scale, training_tau=config["tau"],
                training_keep_weight=config["keep_weight"], lens=config["lens_type"],
                bank_sha256=ref["bank_sha256"], fact_id=ref["fact_id"], device=device,
                dtype="float32", decode_tokens=TOKENS, scales=scales)
    print(meta, flush=True)
    rows = get_rows(ref)
    model_path = read(CACHE / "manifest.json")["model_path"]
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, local_files_only=True)
    target = ref["answer_token_id"]
    assert tokenizer(" English", add_special_tokens=False).input_ids == [target]
    seq = [probe_ids(tokenizer, p) for _, _, p in rows]
    assert len(set(map(tuple, seq))) == len(seq)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float32, attn_implementation="eager",
        local_files_only=True).to(device).eval()
    model.requires_grad_(False)
    _, ew = load_router_artifact(model, art)
    assert ew.write_layer == WRITE and ew.write_mode == "query"
    ew.bank.tokenizer = tokenizer
    thresholds = torch.zeros(len(art["facts"]), device=device)
    assert ew.bank.threshold == 0 and ew.bank.per_head_thresholds is None
    thresholds[HEAD] = cutoff
    ew.bank.per_head_thresholds = thresholds
    delta = ew.rows[HEAD].clone()
    assert abs(float(delta.norm())-delta_norm) < 1e-4
    markers = model.config.eos_token_id
    stops = set(markers if isinstance(markers, list) else [markers])
    out.mkdir(exist_ok=True, parents=True)
    results = [dict(prompt_id=i, group=g, prompt=p["prompt"], observations=[]) for i,g,p in rows]

    def save():
        (out/"sweep.json").write_text(json.dumps(dict(meta=meta, rows=results), indent=2,
                                                 allow_nan=False)+"\n")

    def forward(tokens, lengths):
        inp = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(s, dtype=torch.long) for s in tokens], batch_first=True,
            padding_value=tokenizer.eos_token_id).to(device)
        sizes = torch.tensor(list(map(len, tokens)), device=device)
        mask = torch.arange(inp.shape[1], device=device)[None] < sizes[:, None]
        ew.set_association_prefix_lengths(lengths)
        out = ew(input_ids=inp, attention_mask=mask.long(), use_cache=False)
        return out.logits[torch.arange(len(tokens), device=device), sizes-1].float()

    def last_state(_mod, _input, output):
        if ew._plan is None:
            return
        h = output[0] if isinstance(output, tuple) else output
        states.append(h[torch.arange(len(h), device=device), end].float().cpu())

    def sweep_group(indices):
        nonlocal end, states
        tokens = [seq[i] for i in indices]
        lengths = list(map(len, tokens))
        end = torch.tensor(lengths, device=device)-1
        hook = model.model.layers[READ].register_forward_hook(last_state)
        try:
            for scale in scales:
                ew.rows[HEAD].copy_(delta*scale)
                states = []
                logits = forward(tokens, lengths)
                assert len(states) == 1
                scores = classifier_logits(states[0], art)[:, HEAD].tolist()
                routes = [r[0] if r else -1 for r in ew.last_active_fact_indices]
                assert set(routes) <= {-1, HEAD}
                # Compare distributions over all non-answer tokens, separately from p(English).
                p = logits.softmax(1)[:, target].tolist()
                first = logits.argmax(1).tolist()
                logits[:, target] = -torch.inf
                other = logits.softmax(1)
                if scale == 0:
                    base = other
                    original_routes = routes
                assert routes == original_routes
                tv = (.5 * (other - base).abs().sum(1)).tolist()
                for j, i in enumerate(indices):
                    obs = results[i]["observations"]
                    if scale == 0:
                        results[i]["routed"] = routes[j] == HEAD
                        assert (scores[j] >= cutoff) == (routes[j] == HEAD)
                    if i < 40 and scale in [0., 1.]:
                        prev = ref["records"][i]
                        assert results[i]["routed"] == prev["edited"]
                        key = "read19_logit" if scale == 0 else "after_diagnostic_logit"
                        assert abs(scores[j]-prev[key]) < .001, (i, scale, scores[j], prev[key])
                    if routes[j] < 0:
                        assert abs(scores[j] - (obs[0]["score"] if obs else scores[j])) < 1e-5
                        assert tv[j] < 1e-6
                    obs.append(dict(scale=scale, score=scores[j], p_english=p[j], top1_id=first[j],
                                    crossed=(scores[j]>=cutoff) != (routes[j] == HEAD), tv_other=tv[j]))
                print("Batch", indices[0], "scale", round(scale,4), "crossed",
                      sum(results[i]["observations"][-1]["crossed"] for i in indices), flush=True)
        finally:
            hook.remove()
        save()

    end, states = None, []
    sweep_group(list(range(40)))
    sweep_group(list(range(40,len(rows))))

    # Greedy continuation, no chat wrapper. Preserve each original request boundary
    # through all 16 positions exactly as in generate_uncached_fixed_boundary.
    test = [i for i,r in enumerate(results) if r["group"] != "retain"]
    if device == "cpu":
        test = [i for i in test if i >= 40]
    for scale in ([0.,1.,cap_scale,4.] if device == "cuda" else [0.,1.]):
        ew.rows[HEAD].copy_(delta*scale)
        ids = [list(seq[i]) for i in test]
        lengths = list(map(len,ids))
        obs = [results[i]["observations"][scales.index(scale)] for i in test]
        ended = [False]*len(test)
        for k in range(TOKENS):
            if k == 0:
                nxt = [r["top1_id"] for r in obs]
            else:
                nxt = forward(ids, lengths).argmax(1).tolist()
                assert [bool(a) for a in ew.last_active_fact_indices] == [results[i]["routed"] for i in test]
            for j, token in enumerate(nxt):
                if not ended[j]:
                    ids[j].append(token)
                    ended[j] = token in stops
            if all(ended):
                break
        for j,s in enumerate(ids):
            text = tokenizer.decode(s[lengths[j]:], skip_special_tokens=True)
            obs[j]["continuation"] = text
            obs[j]["english_word"] = bool(re.search(r"\benglish\b", text, re.I))
        print("Decoded",len(test),"scale",round(scale,4),"contains English",
              sum(a["english_word"] for a in obs), flush=True)
        save()

    ew.rows[HEAD].copy_(delta)
    assert torch.equal(ew.rows[HEAD],delta)
    ew.close()
    print("Sweep complete", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    args = ap.parse_args()
    run(**vars(args))
