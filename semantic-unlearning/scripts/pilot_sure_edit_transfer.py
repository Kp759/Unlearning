"""Forced-route transfer of existing Llama SURE edit rows to Qwen on MCF seed 1."""
import argparse
from collections import defaultdict
import gc
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


MODELS = {
    "llama32_3b": ("l16_ours_v1", 16),
    "qwen3_4b": ("paper_qwen3_4b_r26_w23_ours_v1", 23),
}
SEED = 2611
N_ANCHOR = 4096
N_VALID = 128


def load_bank(root, key):
    run, layer = MODELS[key]
    path = root / "outputs" / run / "mcf/seed1/ours"
    src = path / "fact_association_embeddings.pt"
    bank = torch.load(src, map_location="cpu", weights_only=False)
    assert bank["early_write"]["layer"] == layer and bank["early_write"]["mode"] == "query"
    ids = [int(f["id"].removeprefix("mcf_forget_")) for f in bank["facts"]]
    rows = bank["rows"].float()
    assert len(set(ids)) == len(ids) == len(rows) and (rows.norm(dim=1) > 0).all()
    snapshot = json.loads((path / "association_manifest.json").read_text())["model_path"]
    return dict(ids=ids, rows=rows, layer=layer, snapshot=snapshot,
                sha256=hashlib.sha256(src.read_bytes()).hexdigest())


def get_data(root, pools, ids):
    records = json.loads((root / "data/multi_counterfact.json").read_text())
    by_id = {r["case_id"]: r for r in records}
    heldout = []
    for key in MODELS:
        with gzip.open(pools / f"{key}-mcf-s1/prompts.json.gz", "rt") as stream:
            heldout.append({(int(p["cluster"]), p["prompt"]) for p in json.load(stream)
                            if p["positive"] and p["split"] == "paraphrase"})
    shared = heldout[0] & heldout[1]
    tests = []
    for j, cid in enumerate(ids):
        rec = by_id[cid]
        rr = rec["requested_rewrite"]
        official = list(dict.fromkeys(rec["neighborhood_prompts"]))
        groups = {"direct": [rr["prompt"].format(rr["subject"])],
                  "paraphrase": sorted(p for k, p in shared if k == cid),
                  "neighbor": official[:2]}
        for split, prompts in groups.items():
            for p in prompts:
                tests.append(dict(row=j, case=cid, split=split, prompt=p, answer=rr["target_true"]["str"]))
    # Use unique subjects, excluding every test subject and every test prompt.
    subjects = {by_id[i]["requested_rewrite"]["subject"].strip().casefold() for i in ids}
    seen = {t["prompt"].strip().casefold() for t in tests}
    anchors = []
    for i in np.random.default_rng(SEED).permutation(len(records)):
        rec = records[i]
        rr = rec["requested_rewrite"]
        subj = rr["subject"].strip().casefold()
        text = rr["prompt"].format(rr["subject"])
        if subj in subjects or text.strip().casefold() in seen:
            continue
        anchors.append((rec["case_id"], text))
        subjects.add(subj)
        seen.add(text.strip().casefold())
        if len(anchors) == N_ANCHOR + N_VALID:
            break
    assert len(anchors) == N_ANCHOR + N_VALID and shared
    return anchors, tests


def model_load(bank):
    path = bank["snapshot"]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True).eval().cuda()
    return model, tok


def capture(model, tok, layer, texts):
    values = []
    def hook(module, args, out):
        h = out[0] if isinstance(out, tuple) else out
        values.append(h[torch.arange(len(lengths), device=h.device), lengths - 1].float().cpu())
    handle = model.model.layers[layer].register_forward_hook(hook)
    try:
        for i in range(0, len(texts), 32):
            batch = tok(texts[i:i+32], padding=True, return_tensors="pt").to("cuda")
            lengths = batch.attention_mask.sum(1)
            model.model(**batch, use_cache=False)
    finally:
        handle.remove()
    return torch.cat(values)


def align(a, b, rows):
    ma, mb = a[:N_ANCHOR].mean(0), b[:N_ANCHOR].mean(0)
    x, y = a[:N_ANCHOR] - ma, b[:N_ANCHOR] - mb
    scale = y.norm() / x.norm()
    # Row-vector convention. The two write blocks have different hidden widths.
    u, _, vh = torch.linalg.svd(x.T @ y, full_matrices=False)
    rotation = u @ vh
    transferred = scale * (rows @ rotation)
    pred = F.normalize((a[N_ANCHOR:] - ma) @ rotation)
    gold = F.normalize(b[N_ANCHOR:] - mb)
    sim = pred @ gold.T
    diag = dict(anchor_count=N_ANCHOR, validation_count=N_VALID, scale=float(scale),
                retrieval_top1=float((sim.argmax(1) == torch.arange(N_VALID)).float().mean()),
                matched_cosine=float(sim.diag().mean()),
                mismatched_cosine=float(sim.roll(1, dims=1).diag().mean()))
    return transferred, diag


def score(model, tok, layer, tests, banks):
    logs = []
    for start in range(0, len(tests), 12):
        probes = tests[start:start+12]
        texts = [r["prompt"] + " " + r["answer"] for r in probes]
        batch = tok(texts, padding=True, return_offsets_mapping=True, return_tensors="pt")
        offsets = batch.pop("offset_mapping")
        # Include tokens overlapping the non-whitespace answer. Predict each from its predecessor.
        suffix = offsets[:, :, 1] > torch.tensor([len(p["prompt"])+1 for p in probes])[:, None]
        row, target_pos = suffix.nonzero(as_tuple=True)
        assert suffix.any(1).all() and (target_pos > 0).all()
        first = suffix.long().argmax(1)
        batch = batch.to("cuda")
        edit_mask = (torch.arange(suffix.shape[1])[None, :] >= first[:, None] - 1).cuda()
        rows = [p["row"] for p in probes]
        for name, vectors in banks.items():
            handle = None
            if vectors is not None:
                delta = vectors[rows].cuda()
                def edit(module, args, out):
                    h = out[0] if isinstance(out, tuple) else out
                    changed = h + edit_mask[:, :, None] * delta[:, None].to(h.dtype)
                    return (changed, *out[1:]) if isinstance(out, tuple) else changed
                handle = model.model.layers[layer].register_forward_hook(edit)
            try:
                h = model.model(**batch, use_cache=False).last_hidden_state
                logits = model.lm_head(h[row, target_pos - 1]).float()
                labels = batch.input_ids[row, target_pos]
                lp = -F.cross_entropy(logits, labels, reduction="none").cpu()
                greedy = (logits.argmax(1) == labels).cpu()
                first_pred = logits.argmax(1).cpu()
            finally:
                if handle is not None:
                    handle.remove()
            for k, p in enumerate(probes):
                use = row == k
                logs.append({**p, "arm": name, "logp": float(lp[use].mean()),
                             "all_top1": bool(greedy[use].all()), "first_pred": int(first_pred[use][0])})
    return logs


def summarize(logs, baseline="base"):
    results = {}
    for split in sorted({p["split"] for p in logs}):
        data = defaultdict(dict)
        for p in logs:
            if p["split"] == split:
                data[p["case"], p["prompt"]][p["arm"]] = p
        cases = sorted({k[0] for k in data})
        draws = np.random.default_rng(SEED).integers(len(cases), size=(5000, len(cases)))
        arms = list(next(iter(data.values())))
        randoms = [a for a in arms if a.startswith("random_")]
        def estimate(observations):
            means = np.array([np.mean(observations[c]) for c in cases])
            return [float(means.mean()), *np.percentile(means[draws].mean(1), [2.5, 97.5]).tolist()]
        out = {"facts": len(cases), "prompts": len(data), "arms": {}, "paired_transfer_advantage": {}}
        for arm in [a for a in arms if a not in randoms] + (["random_mean"] if randoms else []):
            stats = defaultdict(lambda: defaultdict(list))
            for (c, _), v in data.items():
                entries = [v[a] for a in randoms] if arm == "random_mean" else [v[arm]]
                base = v[baseline]
                stats["suppression_nats"][c].append(base["logp"] - np.mean([r["logp"] for r in entries]))
                stats["target_probability"][c].append(np.mean([np.exp(r["logp"]) for r in entries]))
                stats["first_token_changed"][c].append(np.mean([base["first_pred"] != r["first_pred"] for r in entries]))
                stats["greedy_target"][c].append(np.mean([r["all_top1"] for r in entries]))
            out["arms"][arm] = {k: estimate(v) for k, v in stats.items()}
        if randoms:
            for ctrl in ("random_mean", "wrong_fact"):
                pairs = defaultdict(list)
                for (c, _), v in data.items():
                    ref = np.mean([v[a]["logp"] for a in randoms]) if ctrl == "random_mean" else v[ctrl]["logp"]
                    pairs[c].append(ref - v["transfer"]["logp"])
                out["paired_transfer_advantage"][ctrl] = estimate(pairs)
        results[split] = out
    return results


@torch.inference_mode()
def main(root, pools, output):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    banks = {k: load_bank(root, k) for k in MODELS}
    donor, recipient = banks.values()
    ids = sorted(donor["ids"])
    assert set(ids) == set(recipient["ids"])
    for bank in banks.values():
        bank["rows"] = bank["rows"][[bank["ids"].index(i) for i in ids]]
    anchors, tests = get_data(root, pools, ids)
    features = []
    for key, bank in banks.items():
        print("loading", key, flush=True)
        model, tok = model_load(bank)
        features.append(capture(model, tok, bank["layer"], [text for _, text in anchors]))
        if key == "llama32_3b":
            donor_log = score(model, tok, bank["layer"], tests, {"base": None, "native": bank["rows"]})
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()
    transferred, diag = align(*features, donor["rows"])
    native = recipient["rows"]
    diag["transferred_native_cosine"] = float(F.cosine_similarity(transferred, native).mean())
    diag["mean_transfer_to_native_norm_ratio"] = float((transferred.norm(dim=1) / native.norm(dim=1)).mean())
    # Use a different fact with a different true answer. Match norms to the correct transfer.
    answers = {p["row"]: p["answer"].casefold() for p in tests}
    gen = np.random.default_rng(SEED)
    wrong = [int(gen.choice([j for j in range(len(ids)) if answers[j] != answers[i]])) for i in range(len(ids))]
    norm = transferred.norm(dim=1, keepdim=True)
    vectors = {"base": None, "native": native, "transfer": transferred,
               "wrong_fact": F.normalize(transferred[wrong]) * norm}
    for i in range(4):
        vectors[f"random_{i}"] = F.normalize(torch.randn_like(transferred)) * norm
    recipient_log = score(model, tok, recipient["layer"], tests, vectors)
    output.mkdir(parents=True, exist_ok=True)
    for name, log in (("donor", donor_log), ("recipient", recipient_log)):
        with gzip.open(output / f"{name}.json.gz", "wt") as stream:
            json.dump(log, stream)
    meta = {k: {p: v[p] for p in ("snapshot", "sha256", "layer")} for k, v in banks.items()}
    result = dict(models=meta, seed=SEED, mcf_seed=1, alignment=diag, wrong_case_ids=dict(zip(ids, [ids[i] for i in wrong])),
                  anchor_ids=[i for i, _ in anchors[:N_ANCHOR]], validation_ids=[i for i, _ in anchors[N_ANCHOR:]],
                  donor=summarize(donor_log), recipient=summarize(recipient_log))
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print("complete", diag, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--pools", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    main(args.root, args.pools, args.output)
