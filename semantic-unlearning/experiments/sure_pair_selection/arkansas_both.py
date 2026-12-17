"""Capture Figure 9's complete Arkansas set with the live read-19/write-16 wrapper.

Run with scripts and the repo root on PYTHONPATH. A pre-edit read is SURE's
actual decision. Applying its head to the edited pass is diagnostic only.
With --gaussian the Arkansas threshold is fitted once on the unedited rows,
then used in the live reader. Changes only the in-memory copy of this head.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from linear_router import load_router_artifact
from umap_before_after import probe_ids, classifier_logits

CACHE = Path("outputs/router_diag_ours_control_v1/mcf/seed1")
BANK = Path("outputs/l16_ours_v1/mcf/seed1/ours/fact_association_embeddings.pt")
WRITE, READ, HEAD = 16, 19, 12


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def main(manifest, out, gaussian=False):
    selected = json.loads(manifest.read_text())
    meta = json.loads((CACHE / "manifest.json").read_text())
    probes = json.loads((CACHE / "probes_train.json").read_text())
    indices, records = [], []
    for cls, group in (("forget", "F"), ("retain", "T")):
        want = selected[group]
        assert want["section"] == "train" and len(want["rows"]) == len(want["prompts"]) == 20
        for j, (i, text) in enumerate(zip(want["rows"], want["prompts"]), 1):
            p = probes[i]
            assert "Arkansas" in text and p["prompt"] == text
            assert p["should_fire"] == (cls == "forget")
            assert p["true_facts"] == ([HEAD] if cls == "forget" else [])
            indices.append(i)
            records.append(dict(prompt_id=f"{cls[0].upper()}{j:02}", label=cls, train_row=i,
                                prompt=text, split=p["split"]))
    art = torch.load(BANK, weights_only=False, map_location="cpu")
    assert [r["id"] for r in art["facts"]] == [r["id"] for r in meta["facts"]]
    assert art["facts"][HEAD]["id"] == "mcf_forget_11431" and art["layer"] == READ and art["threshold"] == 0
    assert art["facts"][HEAD]["object"].strip() == "English"
    archive = torch.load(CACHE/"router_train.pt", weights_only=False, map_location="cpu")
    eligible = archive["eligible"][indices]
    assert eligible[:, HEAD].all() and (eligible.sum(1) == 1).all()
    tok = AutoTokenizer.from_pretrained(meta["model_path"], use_fast=True, local_files_only=True)
    seq = [probe_ids(tok, probes[i]) for i in indices]
    assert len(set(map(tuple, seq))) == 40 and tok(" English", add_special_tokens=False).input_ids == [6498]
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(t) for t in seq], batch_first=True,
                                         padding_value=tok.eos_token_id)
    lengths = torch.tensor(list(map(len, seq)))
    mask = (torch.arange(ids.size(1))[None, :] < lengths[:, None]).long()
    model = AutoModelForCausalLM.from_pretrained(meta["model_path"], dtype=torch.float32,
                                                attn_implementation="eager", local_files_only=True).eval()
    model.requires_grad_(False)
    _, ew = load_router_artifact(model, art)
    assert ew.write_layer == WRITE and ew.write_mode == "query"
    print("40 prompts, write", WRITE, "read", READ, "query mode", flush=True)

    def run(edit):
        ew.route_cache.clear()
        if not edit:
            for tokens in seq:
                ew.force_route(tokens, -1)
        state = {}

        def hook(k):
            def record(_module, _inputs, output):
                # Skip the internal reader pass. Record only the output pass,
                # after the block-16 addition hook, at each final non-pad token.
                if ew._plan is None:
                    return
                h = output[0] if isinstance(output, tuple) else output
                state[k] = h[torch.arange(len(seq)), lengths-1].float().clone()
            return record

        hooks = [model.model.layers[k].register_forward_hook(hook(k)) for k in (15, 16, 19)]
        try:
            ew.set_association_prefix_lengths(lengths.tolist())
            result = ew(input_ids=ids, attention_mask=mask, use_cache=False)
            last = result.logits[torch.arange(len(seq)), lengths-1].float()
            state["p"] = last.softmax(1)[:, 6498]
            state["top1"] = last.argmax(1)
            state["route"] = [r[0] if r else -1 for r in ew.last_active_fact_indices]
            state["score"] = classifier_logits(state[READ], art)[:, HEAD]
        finally:
            for h in hooks:
                h.remove()
        return state

    a = run(False)
    assert torch.equal(a["score"] >= 0, archive["active"][indices])
    cutoff = 0.
    fit = None
    if gaussian:
        # Equalize the two Gaussian standardized distances. Use the same
        # population SD convention as read_story.moments, in logit units.
        f, r = np.split(a["score"].double().numpy(), 2)
        mf, mr, sf, sr = f.mean(), r.mean(), f.std(), r.std()
        assert mf > mr and min(sf, sr) > 0
        cutoff = float((sr * mf + sf * mr) / (sf + sr))
        fit = dict(mu_forget=mf, mu_retain=mr, sigma_forget=sf, sigma_retain=sr,
                   gamma=(mf-mr)/(sf+sr), boundary=cutoff, ddof=0)
        assert ew.bank.gate_mode == "threshold" and ew.bank.threshold == 0.
        old = ew.bank.per_head_thresholds
        thresholds = torch.full((len(art["facts"]),), ew.bank.threshold) if old is None else old.clone()
        thresholds[HEAD] = cutoff
        ew.bank.per_head_thresholds = thresholds
        print("Fixed pre-edit Gaussian threshold", fit, flush=True)
    b = run(True)
    live = torch.tensor(b["route"])
    fire = live == HEAD
    assert a["route"] == [-1] * 40 and set(b["route"]) <= {-1, HEAD}
    assert torch.equal(fire, a["score"] >= cutoff)
    assert torch.equal(a[15], b[15])
    delta = ew.rows[HEAD].cpu().float()
    assert torch.equal(b[WRITE], a[WRITE] + fire[:, None] * delta)
    assert torch.equal(a[READ][~fire], b[READ][~fire])
    assert torch.equal(a["p"][~fire], b["p"][~fire])
    cache = torch.load(CACHE/"states_train.pt", weights_only=True, mmap=True, map_location="cpu")
    ref = cache["states"][list(cache["layers"]).index(WRITE)][indices].float()
    agreement = torch.nn.functional.cosine_similarity(ref, a[WRITE])
    assert agreement.min() > .9999
    for i, row in enumerate(records):
        row.update(edited=bool(fire[i]), read19_logit=float(a["score"][i]),
                   after_diagnostic_logit=float(b["score"][i]),
                   prob_before=float(a["p"][i]), prob_after=float(b["p"][i]),
                   top1_before=int(a["top1"][i]), top1_after=int(b["top1"][i]))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/"both_states.npz", before=a[WRITE].numpy(), after=b[WRITE].numpy(),
                        delta=delta.numpy(), rows=np.array(indices))
    info = dict(read=READ, write=WRITE, fact_id=art["facts"][HEAD]["id"], dtype="float32",
                rows_sha256=digest(manifest), bank_sha256=digest(BANK), capture_sha256=digest(Path(__file__)),
                states_sha256=digest(out/"both_states.npz"), min_cached_cosine=float(agreement.min()),
                routes_match_archive=torch.equal(fire, archive["active"][indices]),
                original_routes_verified=True, threshold=cutoff, gaussian_before=fit,
                answer_token_id=6498, weight_norm=float(art["router_weight"][HEAD].norm()),
                block15_equal=True, write_verified=True, records=records)
    (out/"both_pairs.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")
    print("Routed forget / retain", int(fire[:20].sum()), int(fire[20:].sum()),
          "unchanged", int((~fire).sum()), "minimum cached cosine", info["min_cached_cosine"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gaussian", action="store_true")
    main(**vars(parser.parse_args()))
