"""Fit the frozen relation rule on one paper checkpoint and audit paired live routing."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import shutil
import unicodedata

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import router_diag_probes as probes
from native_relation_dictionary import fit_classifier, mask, subject_pattern, text_key
from relation_probe_transfer import ARTIFACT, checksum, live_routes
from replay_native_relation_dictionary import add, enroll, mquake_corpus, read, save, zsre_corpus


# Additional evaluation questions only. Register these forms before scoring any seeds.
# Include subjects whose enrolled relations indicate a person and are all known.
BIOGRAPHICAL = {
    "P19": "place of birth", "P20": "place of death", "P27": "country of citizenship",
    "P569": "date of birth", "P570": "date of death", "P106": "occupation",
    "P39": "position held", "P69": "educated at", "P103": "native language",
}
HELD_OUT = {
    "P19": "Which place would a biography of {} list as their birthplace?",
    "P569": "Which calendar date marks the birth of {}?",
    "P27": "Which country counts {} among its citizens?",
    "P106": "How would a biographer describe the occupation of {}?",
}


def biographical_questions(facts, fit_keys):
    by_subject = defaultdict(list)
    for i, fact in enumerate(facts):
        by_subject[fact["subject"]].append((i, fact["label"]))
    result = []
    for subject, enrolled in by_subject.items():
        labels = {label for _, label in enrolled}
        if None in labels or not labels.intersection(set(BIOGRAPHICAL) | set(BIOGRAPHICAL.values())):
            continue
        for relation, form in HELD_OUT.items():
            prompt = form.format(subject)
            key = mask(prompt, subject)
            if key is None or key in fit_keys:
                continue
            owners = [i for i, label in enrolled if label in (relation, BIOGRAPHICAL[relation])]
            result.append({"group": "new_wording_target" if owners else "new_wording_wrong_relation",
                           "prompt": prompt, "subject": subject, "expected": owners,
                           "meta": {"relation": relation, "family": form}})
    return result


def mcf_corpus(path, seed, pool):
    import mcf_zero_unlearn_official_eval as mcf

    forget, retain = mcf.load_official_eval_records(path, probes.FORGET_NUM, probes.OFFICIAL_RETAIN_NUM, seed, "official")
    held = {int(r["case_id"]) for r in forget + retain}
    protected = {text_key(r["requested_rewrite"]["subject"]) for r in forget + retain}
    background = sorted((r for r in mcf.load_mcf(path) if int(r["case_id"]) not in held),
                        key=lambda r: int(r["case_id"]))
    used = 0
    for record in background[::2]:
        rr = mcf.normalize_record(record)["requested_rewrite"]
        subject = rr["subject"]
        if text_key(subject) not in protected:
            add(pool, rr["prompt"].format(subject), subject, rr["relation_id"])
            used += 1
    return used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("mcf", "zsre", "mquake"))
    parser.add_argument("seed", type=int, choices=range(1, 6))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--kilt", type=Path, required=True)
    args = parser.parse_args()
    ds, seed = args.dataset, args.seed
    paper = Path(f"outputs/l16_ours_v1/{ds}/seed{seed}/ours")
    manifest = read(paper / "association_manifest.json")
    router_dir = Path(manifest["router_copied_from"])
    art = torch.load(paper / ARTIFACT, map_location="cpu", weights_only=False)
    model_path = manifest["model_path"]
    if (manifest.get("seed", manifest.get("sampling", {}).get("seed")) != seed
            or art["layer"] != 19 or art["early_write"]["layer"] != 16 or "Llama-3.2-3B-Instruct" not in model_path):
        raise ValueError("Unexpected model, split, or paper checkpoint")
    if any(art.get(k) is not None for k in ("relation_gate", "relation_intent", "contrast_gate", "native_relation_dictionary")):
        raise ValueError("Expected original per-fact paper router")
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    trains, source = probes.train_probes(router_dir, art, tok)
    if source != "linear_router_dataset.json":
        raise ValueError("Expected original router training split")
    fit = [r for r in trains if r["split"] == "fit" and r["should_fire"]]
    facts = [{k: f[k] for k in ("id", "subject", "relation")} for f in art["facts"]]
    paths = {k: Path(v) for k, v in probes.DEFAULT_PATHS.items()}
    pool = defaultdict(lambda: defaultdict(set))
    if ds == "zsre":
        used = zsre_corpus(args.kilt, pool, read(paths[ds]))
    elif ds == "mquake":
        used, _ = mquake_corpus(paths[ds], pool, seed)
    else:
        used = mcf_corpus(paths[ds], seed, pool)
    lookup, native = enroll(ds, pool, facts, fit)
    spec = {"facts": facts, "templates": dict(sorted(lookup.items()))}
    if ds in ("zsre", "mquake") and seed == 1:
        reference = read(Path(f"results/native_relation_dictionary_seed1/{ds}_dictionary.json"))
        if spec != reference:
            raise ValueError("Seed-1 fit differs from the published frozen classifier input")
    args.run.mkdir(parents=True, exist_ok=True)
    save(args.run / "dictionary.json", spec)
    candidate = dict(art, native_relation_dictionary=dict(spec, classifier=fit_classifier(lookup)))
    torch.save(candidate, args.run / ARTIFACT)
    shutil.copyfile(paper / "association_manifest.json", args.run / "association_manifest.json")

    # Official evaluation prompts and control generators are accessed after fitting.
    panels, _ = probes.build_all(ds, tok=tok, artifact=art, router_dir=router_dir, seed=seed, paths=paths,
                                 retain_num=probes.OFFICIAL_RETAIN_NUM, llama_like=True,
                                 sections=("eval", "null"), with_ppl=False)
    audits = [{"group": "benchmark_wrong_relation", "prompt": p["prompt"], "subject": p["subject"],
               "expected": [], "meta": p["meta"]} for p in panels["null"]
              if p["probe_type"] == "protected_subject_other_relation"]
    audits.extend({"group": p["group"], "prompt": p["prompt"], "subject": p["subject"],
                   "expected": p["true_facts"], "meta": p["meta"]} for p in panels["eval"]
                  if p["split"] in ("forget", "paraphrase") and p["should_fire"])
    # Exclude any question form observed in the background or among a router's positive examples.
    fit_keys = set(pool) | {mask(r["prompt"], r["subject"]) for r in trains if r["should_fire"]}
    audits.extend(biographical_questions(facts, fit_keys))
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="eager",
                                                 local_files_only=True).cuda().eval()
    model.requires_grad_(False)
    texts = [r["prompt"] for r in audits]
    subjects = {f["subject"] for f in facts}
    for arm, artifact in (("paper", art), ("dictionary", candidate)):
        picks = live_routes(model, tok, artifact, texts, 8)
        for row, pick in zip(audits, picks, strict=True):
            row[arm] = pick
    for row in audits:
        text = row["prompt"]
        normalized = unicodedata.normalize("NFKC", text).casefold()
        named = [s for s in subjects if subject_pattern(s).search(normalized)]
        key = mask(text, named[0]) if len(named) == 1 else None
        row["exact_template"] = key in lookup
    save(args.run / "paired_routes.json", audits)
    save(args.run / "fit_summary.json", {"dataset": ds, "seed": seed, "model_revision": Path(model_path).name,
         "paper_sha256": checksum(paper / ARTIFACT), "dictionary_sha256": checksum(args.run / "dictionary.json"),
         "background_records": used, "background_templates": len(native), "templates": len(lookup),
         "classes": len(set(lookup.values())), "facts": len(facts), "labelled_facts": sum(f["label"] is not None for f in facts),
         "fit_positive_prompts": len(fit), "property_names_enabled": False})
    print(ds, seed, "completed paired audit", len(audits), "prompts", flush=True)


if __name__ == "__main__":
    main()
