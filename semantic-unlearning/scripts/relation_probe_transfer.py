"""Attach the frozen seed-1 MCF relation check to a zsRE or MQuAKE paper run.

Known Wikidata IDs use their class probability. Other facts use the distribution
of the same classifier on the fact's fit-positive wordings. Both use the original
MCF cutoff. The live wrong-relation audit uses the same prompts for both arms.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import torch
from torch.nn import functional as F

from cache_router_states import capture_last_token_states, subject_match_of
from early_write import load_early_write_artifact
from fit_relation_gate import relation_prompts
from linear_router import relation_log_probs


ARTIFACT = "fact_association_embeddings.pt"
SOURCE = Path("outputs/mcf_multiseed_ours_relgate_v1/seed1/L19/router")


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(prompt):
    return " ".join(prompt.casefold().split())


def fact_profiles(relations, facts, owners, fit_probs):
    """One-hot for a known class, empirical mean for an uncovered fact. No bypass."""
    class_of = {r: i for i, r in enumerate(relations)}
    indices = torch.tensor([class_of.get(f["relation"], -1) for f in facts])
    counts = torch.bincount(owners, minlength=len(facts))
    if (counts[indices < 0] == 0).any():
        raise ValueError("An uncovered fact has no fit positives for its relation profile")
    profiles = fit_probs.new_zeros(len(facts), len(relations))
    profiles.index_add_(0, owners, fit_probs)
    profiles /= counts.clamp_min(1)[:, None]
    known = indices >= 0
    profiles[known] = F.one_hot(indices[known], len(relations)).to(profiles)
    torch.testing.assert_close(profiles.sum(1), torch.ones_like(counts, dtype=profiles.dtype))
    return indices, profiles, counts


@torch.inference_mode()
def live_routes(model, tok, artifact, prompts, batch_size):
    wrapper, _ = load_early_write_artifact(model, artifact)
    wrapper.bank.tokenizer = tok
    result = []
    try:
        for start in range(0, len(prompts), batch_size):
            batch = tok(prompts[start:start + batch_size], padding=True, return_tensors="pt")
            mask = batch["attention_mask"]
            result.extend(wrapper._route(batch["input_ids"].to(model.device), mask.to(model.device),
                                         mask.sum(-1).tolist()))
    finally:
        wrapper.close()
    return result


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", choices=("zsre", "mquake"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ds, root = args.dataset, args.out
    paper = Path(f"outputs/l16_ours_v1/{ds}/seed1/ours")
    reference = Path(f"outputs/{ds}_multiseed_ours_v1/seed1/L19/router")
    diag = Path(f"outputs/router_diag_ours_control_v1/{ds}/seed1")
    manifest = read(paper / "association_manifest.json")
    art = torch.load(paper / ARTIFACT, map_location="cpu", weights_only=False)
    source = torch.load(SOURCE / ARTIFACT, map_location="cpu", weights_only=False)
    gate = source["relation_gate"]
    layer, facts = int(gate["layer"]), art["facts"]
    if not (layer == art["layer"] == 19 and art["early_write"]["layer"] == 16
            and subject_match_of(art) == "fuzzy" and manifest["seed"] == 1):
        raise ValueError("Expected the seed-1 L19/L16 paper router with fuzzy subject matching")
    if any(art.get(key) is not None for key in ("relation_gate", "contrast_gate", "relation_intent")):
        raise ValueError("Paper reference already carries an extra gate")
    fact_order = [f["id"] for f in facts]
    if fact_order != [f["id"] for f in read(diag / "manifest.json")["facts"]]:
        raise ValueError("Diagnostic probes and paper checkpoint disagree on fact order")
    if Path(read(SOURCE / "association_manifest.json")["model_path"]).resolve() != Path(manifest["model_path"]).resolve():
        raise ValueError("Probe and receiving router use different backbones")

    fit_data = read(reference / "linear_router_dataset.json")
    fit = [r for r in fit_data if r["split"] == "fit" and r["kind"] == "positive"]
    row_of = {fid: i for i, fid in enumerate(fact_order)}
    owners = torch.tensor([row_of[r["owner_fact_id"]] for r in fit])
    tok = AutoTokenizer.from_pretrained(manifest["model_path"], local_files_only=True)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(manifest["model_path"], torch_dtype=torch.bfloat16,
                                                 attn_implementation="eager", local_files_only=True).cuda().eval()
    model.requires_grad_(False)
    model.config.use_cache = False
    h = capture_last_token_states(model, tok([r["prompt"] for r in fit])["input_ids"], [layer],
                                  batch_size=32, pad_id=tok.pad_token_id)[0].float()
    weight, bias = gate["weight"].float(), gate["bias"].float()
    probs = (F.normalize(h, dim=-1) @ weight.T + bias).softmax(-1)
    indices, profiles, counts = fact_profiles(gate["relations"], facts, owners, probs)
    transferred = dict(gate, fact_relation=indices, profile=profiles, mode="known_label_or_fit_profile")
    candidate = dict(art, relation_gate=transferred)
    cutoff = float(gate["min_log_prob"])
    fit_score = relation_log_probs(h, weight, bias, indices, profiles)[torch.arange(len(fit)), owners]
    dest = root / "probe"
    dest.mkdir(parents=True, exist_ok=True)
    torch.save(candidate, dest / ARTIFACT)
    shutil.copyfile(paper / "association_manifest.json", dest / "association_manifest.json")
    report = {
        "dataset": ds, "seed": 1, "model_revision": Path(manifest["model_path"]).name,
        "paper_artifact_sha256": checksum(paper / ARTIFACT), "source_probe_artifact_sha256": checksum(SOURCE / ARTIFACT),
        "source_probe": str(SOURCE), "source_prompt_count": gate["probe_prompts"], "relation_classes": gate["relations"],
        "min_log_prob": cutoff, "min_prob": float(torch.tensor(cutoff).exp()), "threshold_source": "frozen MCF seed 1",
        "fit_positives": len(fit), "fit_positives_passing": int((fit_score >= cutoff).sum()),
        "known_label_facts": int((indices >= 0).sum()), "fit_profile_facts": int((indices < 0).sum()),
        "facts": [{"id": f["id"], "relation": f["relation"], "fit_positives": int(n),
                   "class_index": int(idx), "profile": p.tolist() if idx < 0 else None}
                  for f, n, idx, p in zip(facts, counts, indices, profiles, strict=True)],
    }
    save(root / "transfer.json", report)
    print(f"{ds}: attached MCF gate to {len(facts)} facts, {report['fit_profile_facts']} using fit profiles", flush=True)

    # Record possible cross-dataset overlap for the unmodified MCF probe.
    source_prompts = relation_prompts("data/multi_counterfact.json", 1, [f["subject"] for f in source["facts"]],
                                      cap=2000, suffix_share=gate["suffix_share"])
    if sum(map(len, source_prompts.values())) != gate["probe_prompts"]:
        raise ValueError("Reconstructed MCF probe training corpus has a different size")
    source_texts = {norm(p) for prompts in source_prompts.values() for p in prompts}
    fit_texts = {norm(r["prompt"]) for r in fit}
    router_splits = {}
    for r in fit_data:
        router_splits.setdefault(norm(r["prompt"]), set()).add(r["split"])
    eval_probes = read(diag / "probes_eval.json")
    nulls = [p for p in read(diag / "probes_null.json") if p["probe_type"] == "protected_subject_other_relation"]
    if not nulls or any(p["should_fire"] for p in nulls):
        raise ValueError("Expected same-subject negative controls")
    prompts = [p["prompt"] for p in nulls]
    decisions = {arm: live_routes(model, tok, a, prompts, 8) for arm, a in (("paper", art), ("probe", candidate))}
    audit = [
        {"prompt": p["prompt"], "subject": p["subject"], "meta": p["meta"],
         "in_mcf_probe_fit": norm(p["prompt"]) in source_texts, "in_target_positive_fit": norm(p["prompt"]) in fit_texts,
         "target_router_splits_seen": sorted(router_splits.get(norm(p["prompt"]), ())),
         **{arm: fact_order[rows[i]] if rows[i] >= 0 else None for arm, rows in decisions.items()}}
        for i, p in enumerate(nulls)
    ]
    save(root / "wrong_relation_routes.json", audit)
    overlaps = {}
    for split in ("forget", "paraphrase"):
        group = [norm(p["prompt"]) for p in eval_probes if p["split"] == split and p["should_fire"]]
        overlaps[split] = {"prompts": len(group), "exact_in_mcf_probe_fit": sum(p in source_texts for p in group),
                           "exact_in_target_positive_fit": sum(p in fit_texts for p in group)}
    report["exact_prompt_overlap"] = overlaps
    save(root / "transfer.json", report)
    print(f"{ds}: audited {len(prompts)} same-subject controls with both live routers", flush=True)


if __name__ == "__main__":
    main()
