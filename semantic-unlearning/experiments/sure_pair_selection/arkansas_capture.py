"""MCF seed 1, Arkansas. Capture the Figure 9 forget prompts and project them jointly.

From the repository root with scripts on PYTHONPATH:
  python .../arkansas_capture.py capture --rows .../fig9-rows.json --out RUN
  python .../arkansas_capture.py project --out RUN

Only F01-F20 enter either pass. The before pass bypasses the write, the after pass
uses the deployed reader's live route. No diagnostic boundary or refit is used.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from umap_before_after import UMAP_PARAMS, capture_points, live_route, probe_ids

CACHE = Path("outputs/router_diag_ours_control_v1/mcf/seed1")
RUN = Path("outputs/l16_ours_v1/mcf/seed1/ours")
FACT = "mcf_forget_11431"
W, R = 16, 19


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cpu_greedy(model, tok, tokens, routes, delta, records):
    """Continue the verified first-token outputs with KV caching on CPU.

    Repeat each prompt with the write disabled/enabled. For the first step the
    hook writes only to the final input token. Cached steps contain one new
    token each, to which the exact same query-mode rule applies.
    """
    import torch
    n = len(tokens)
    width = max(map(len, tokens))
    ids = torch.tensor([[tok.pad_token_id] * (width - len(t)) + list(t) for t in tokens] * 2)
    mask = torch.tensor([[0] * (width - len(t)) + [1] * len(t) for t in tokens] * 2)
    add = torch.tensor([False] * n + [r >= 0 for r in routes])
    cache, generated = None, []

    def add_row(_m, _a, output):
        h = output[0] if isinstance(output, tuple) else output
        h[add, -1] += delta
        return output

    hook = model.model.layers[W].register_forward_hook(add_row)
    try:
        with torch.inference_mode():
            for step in range(16):
                pos = (mask.cumsum(dim=1) - 1).clamp_min(0)[:, -ids.shape[1]:]
                result = model(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=cache,
                               use_cache=True, logits_to_keep=1)
                cache = result.past_key_values
                ids = result.logits[:, -1].argmax(-1, keepdim=True)
                mask = torch.cat([mask, torch.ones_like(ids)], 1)
                generated.append(ids)
        for i, seq in enumerate(torch.cat(generated, dim=1).tolist()):
            rec = records[i % n]
            when = "before" if i < n else "after"
            assert tok.decode([seq[0]]) == rec["top1_" + when]
            if tok.eos_token_id in seq:
                seq = seq[:seq.index(tok.eos_token_id)]
            rec["greedy_" + when] = tok.decode(seq, skip_special_tokens=True)
    finally:
        hook.remove()


def capture(rows, out, device):
    import torch
    from linear_router import load_router_artifact
    from transformers import AutoModelForCausalLM, AutoTokenizer

    manifest = json.loads((CACHE / "manifest.json").read_text())
    probe_list = json.loads((CACHE / "probes_train.json").read_text())
    chosen = json.loads(rows.read_text())["F"]
    ix = chosen["rows"]
    prompts = [probe_list[i] for i in ix]
    assert chosen["section"] == "train" and len(set(ix)) == len(ix) == 20
    assert [p["prompt"] for p in prompts] == chosen["prompts"]
    assert all(p["should_fire"] and "Arkansas" in p["prompt"] for p in prompts)
    bank = RUN / "fact_association_embeddings.pt"
    art = torch.load(bank, map_location="cpu", weights_only=False)
    ids = [f["id"] for f in art["facts"]]
    assert ids == [f["id"] for f in manifest["facts"]]
    head = ids.index(FACT)
    assert head == 12 and all(p["true_facts"] == [head] for p in prompts)
    assert manifest["facts"][head]["relation"] == "P37"
    answer = str(art["facts"][head]["object"]).strip()
    assert answer == "English", answer
    assert art["layer"] == R and art["threshold"] == 0
    archived = torch.load(CACHE / "router_train.pt", map_location="cpu", weights_only=False)
    archived_routes = [int(archived["fact"][i]) if archived["active"][i] else -1 for i in ix]

    path = manifest["model_path"]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tokens = [probe_ids(tok, p) for p in prompts]
    assert len({tuple(seq) for seq in tokens}) == 20
    answer_ids = tok(" " + answer, add_special_tokens=False).input_ids
    print("Read", R, "write", W, "object", answer, answer_ids, "prompts", len(prompts), flush=True)
    cpu = device == "cpu"
    dtype = torch.float32 if cpu else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype,
                                                attn_implementation="eager", local_files_only=True).to(device).eval()
    model.requires_grad_(False)
    _, ew = load_router_artifact(model, art)
    assert ew.write_layer == W and ew.write_mode == "query"
    routes = [live_route(ew, t) for t in tokens]
    print("live routes", routes, "archived", archived_routes, flush=True)
    assert set(routes) <= {head, -1}
    before, after, records = capture_points(ew, tok, tokens, routes, [answer]*len(tokens), gen_tokens=0 if cpu else 16)
    assert torch.equal(before[:W], after[:W]), "An earlier block changed"
    delta = ew.rows[head].detach().cpu().float()
    expected = before[W].to(dtype) + torch.tensor([int(r == head) for r in routes])[:, None] * delta.to(dtype)
    max_error = (expected.float() - after[W]).abs().max().item()
    print("max absolute error against rounded edit", max_error, flush=True)
    if max_error != 0:
        raise ValueError("Layer-16 change did not reproduce the actual write")
    cache = torch.load(CACHE / "states_train.pt", weights_only=True, mmap=True, map_location="cpu")
    ref = cache["states"][list(cache["layers"]).index(W)][ix].float()
    corr = torch.nn.functional.cosine_similarity(ref, before[W])
    print("Minimum cosine with saved pre-edit states", corr.min().item(), flush=True)
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out / "states.npz", before=before[W].numpy(), after=after[W].numpy(),
                        delta=delta.numpy(), rows=np.array(ix))
    if cpu:
        ew.close()
        cpu_greedy(model, tok, tokens, routes, delta, records)
    for k, rec in enumerate(records):
        rec.update(prompt_id=f"F{k+1:02}", prompt=prompts[k]["prompt"], split=prompts[k]["split"],
                   train_row=ix[k], last_prompt_token=tok.decode([tokens[k][-1]]), archived_route=archived_routes[k])
        for when in ("before", "after"):
            rec["mentions_" + when] = bool(re.search(r"\bEnglish\b", rec["greedy_" + when], re.I))
    info = dict(fact_id=FACT, dataset="mcf", seed=1, read=R, write=W, model="Llama-3.2-3B-Instruct",
                mode=ew.write_mode, head=head, object=answer, token_ids=answer_ids, greedy_tokens=16,
                bank_sha256=sha(bank), rows_sha256=sha(rows), capture_sha256=sha(Path(__file__)),
                dtype=str(dtype), min_cached_cosine=corr.min().item(), earlier_blocks_equal=True, rounded_write_max_error=max_error,
                routes_match=routes == archived_routes, device="cpu" if cpu else torch.cuda.get_device_name(), records=records)
    (out / "pairs.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print("Saved", len(records), "pairs", flush=True)


def project(out):
    from umap import UMAP
    from importlib.metadata import version
    from scipy.sparse.csgraph import connected_components

    raw = np.load(out / "states.npz")
    a, b = raw["before"], raw["after"]
    moved = np.flatnonzero(np.any(a != b, axis=1))
    # One unsupervised fit on both passes. Reuse coordinates for exact duplicates.
    x = np.concatenate((a, b[moved]))
    options = dict(UMAP_PARAMS, metric="cosine", n_components=2, n_jobs=1)
    model = UMAP(**options).fit(x)
    xy = model.embedding_
    ncomp, comp = connected_components(model.graph_, directed=False)
    p = xy[:len(a)]
    q = p.copy()
    q[moved] = xy[len(a):]
    assert a.shape == b.shape and p.shape == q.shape == (20, 2) and np.isfinite(xy).all()
    meta = dict(implementation="umap-learn", version=version("umap-learn"), params=options,
                n_components_graph=int(ncomp), components=comp.tolist(), n_unique_input_rows=len(x),
                before=p.tolist(), after=q.tolist(), states_sha256=sha(out / "states.npz"))
    (out / "map.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print("UMAP", x.shape, "graph components", ncomp, "sizes", np.bincount(comp))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("capture", "project"))
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    args = parser.parse_args()
    if args.mode == "capture":
        capture(args.rows, args.out, args.device)
    else:
        project(args.out)
