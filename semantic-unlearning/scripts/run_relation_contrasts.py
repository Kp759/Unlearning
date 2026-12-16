"""Diagnostic replay or paired live L19/W16 evaluation. No base-model weight updates."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

from relation_contrasts import ContrastGuard, fit_guard

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = ROOT / "results/native_relation_3b_five_seeds"
DATASETS = ("mcf", "zsre", "mquake")


def load_archive(dataset, seed):
    directory = ARCHIVES / dataset / f"seed{seed}"
    manifest = json.loads((ARCHIVES / "per_seed.json").read_text())
    hashes = next(x["sha256_uncompressed"] for x in manifest
                  if x["dataset"] == dataset and x["seed"] == seed)

    def read(filename):
        data = gzip.decompress((directory / filename).read_bytes())
        if hashlib.sha256(data).hexdigest() != hashes[filename]:
            raise ValueError(f"Unexpected inputs: {directory / filename}")
        return json.loads(data)

    return read("dictionary.json.gz"), read("paired_routes.json.gz")


def summarize(rows):
    """Score only after routing. Each seed-prompt pair counts once."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    result = {}
    for group, examples in sorted(groups.items()):
        positives = bool(examples[0]["expected"])
        if any(bool(e["expected"]) != positives for e in examples):
            raise ValueError(f"Mixed supervision for {group}")
        counts = {"n": len(examples), "metric": "correct" if positives else "fires"}
        for arm in ("paper", "dictionary", "guard"):
            counts[arm] = sum(e[arm] in e["expected"] if positives else e[arm] >= 0 for e in examples)
        changed = [e for e in examples if e["guard"] != e["dictionary"]]
        counts["vetoes"] = len(changed)
        if any(e["guard"] != -1 or e["dictionary"] < 0 for e in changed):
            raise ValueError("Guard must only veto")
        if changed and "tv" in changed[0]:
            counts["vetoed_mean_next_token_tv"] = sum(e["tv"] for e in changed) / len(changed)
            counts["vetoed_top1_changes"] = sum(e["top1_changed"] for e in changed)
        result[group] = counts
    return result


def live(dataset, seed, checkpoint, spec, guard, rows):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from early_write import load_early_write_artifact
    from relation_probe_transfer import ARTIFACT, live_routes

    path = checkpoint / dataset / f"seed{seed}"
    manifest = json.loads((path / "association_manifest.json").read_text())
    art = torch.load(path / ARTIFACT, map_location="cpu", weights_only=False)
    current = art["native_relation_dictionary"]
    if (current["facts"] != spec["facts"] or current["templates"] != spec["templates"]
            or int(art["layer"]) != 19 or int(art["early_write"]["layer"]) != 16
            or current.get("contrast_guard") is not None):
        raise ValueError(f"Unexpected reference checkpoint in {path}")
    candidate = dict(art, native_relation_dictionary=dict(current, contrast_guard=guard))
    tok = AutoTokenizer.from_pretrained(manifest["model_path"], local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        manifest["model_path"], dtype=torch.bfloat16, attn_implementation="eager",
        local_files_only=True).cuda().eval()
    model.requires_grad_(False)
    texts = [r["prompt"] for r in rows]
    for arm, artifact in (("dictionary", art), ("guard", candidate)):
        picks = live_routes(model, tok, artifact, texts, 8)
        for row, pick in zip(rows, picks, strict=True):
            row["archived_" + arm] = row[arm]
            row[arm] = int(pick)

    # Only compute the extra two forwards where the paired decisions differ.
    # Use the same tokens, varying only the route. The base action is -1.
    wrapper, _ = load_early_write_artifact(model, candidate)
    wrapper.bank.tokenizer = tok
    try:
        with torch.no_grad():
            for row in rows:
                if row["dictionary"] == row["guard"]:
                    continue
                if row["guard"] != -1:
                    raise ValueError("Unexpected non-veto change")
                ids = tok(row["prompt"], return_tensors="pt").input_ids.to(model.device)
                probs = []
                for arm in ("dictionary", "guard"):
                    wrapper.force_route(ids[0].tolist(), row[arm])
                    wrapper.set_association_prefix_lengths([ids.shape[1]])
                    logits = wrapper(input_ids=ids, attention_mask=torch.ones_like(ids),
                                     use_cache=False).logits[0, -1].float()
                    probs.append(logits.softmax(-1))
                row["tv"] = float((probs[0] - probs[1]).abs().sum().item() / 2)
                row["top1_changed"] = bool(probs[0].argmax() != probs[1].argmax())
    finally:
        wrapper.close()


def run(dataset, seed, checkpoint, guard):
    spec, rows = load_archive(dataset, seed)
    verifier = ContrastGuard(spec["facts"], spec["templates"], guard)
    for r in rows:
        r["guard"] = verifier.apply(r["prompt"], r["dictionary"])
    if checkpoint is not None:
        live(dataset, seed, checkpoint, spec, guard, rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--seed", type=int, choices=range(1, 6))
    p.add_argument("--live-root", type=Path, help="Trusted native_relation_multiseed_v1 checkpoint root")
    p.add_argument("--out", type=Path, help="Write aggregate JSON here")
    p.add_argument("--cloze", action="store_true", help="Also check normalized completion templates")
    args = p.parse_args()
    if args.live_root and not (args.dataset and args.seed):
        p.error("Choose one dataset and seed per GPU process.")
    guard = fit_guard(cloze=args.cloze)
    combined = []
    report = {"mode": "live" if args.live_root else "replay", "cloze": args.cloze, "runs": {}}
    for ds in ([args.dataset] if args.dataset else DATASETS):
        for seed in ([args.seed] if args.seed else range(1, 6)):
            rows = run(ds, seed, args.live_root, guard)
            combined.extend(rows)
            report["runs"][f"{ds}/seed{seed}"] = summarize(rows)
    report["pooled"] = summarize(combined)
    if args.live_root:
        report["replay_disagreements"] = {
            arm: sum(r[arm] != r["archived_" + arm] for r in combined)
            for arm in ("dictionary", "guard")}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(args.out)
    print(json.dumps(report["pooled"], indent=2))


if __name__ == "__main__":
    main()
