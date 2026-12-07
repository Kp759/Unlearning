"""Apply the published dictionary to a copy of the seed-1 paper checkpoint and audit live routes."""
import argparse
import gzip
import json
from pathlib import Path
import shutil

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from native_relation_dictionary import fit_classifier
from relation_probe_transfer import ARTIFACT, live_routes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("zsre", "mquake"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--property-names", action="store_true")
    args = parser.parse_args()
    ds = args.dataset
    paper = Path(f"outputs/l16_ours_v1/{ds}/seed1/ours")
    manifest = json.loads((paper / "association_manifest.json").read_text())
    spec = json.loads(Path(f"results/native_relation_dictionary_seed1/{ds}_dictionary.json").read_text())
    if args.property_names:
        spec["property_names"] = json.loads(Path(f"results/native_relation_dictionary_seed1/{ds}_property_names.json").read_text())
    art = torch.load(paper / ARTIFACT, map_location="cpu", weights_only=False)
    if any(art.get(k) is not None for k in ("relation_gate", "relation_intent", "contrast_gate", "native_relation_dictionary")):
        raise ValueError("Expected original paper checkpoint without extra relation checks")
    spec["classifier"] = fit_classifier(spec["templates"])
    art["native_relation_dictionary"] = spec
    args.run.mkdir(parents=True, exist_ok=True)
    torch.save(art, args.run / ARTIFACT)
    shutil.copyfile(paper / "association_manifest.json", args.run / "association_manifest.json")
    tok = AutoTokenizer.from_pretrained(manifest["model_path"], local_files_only=True)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(manifest["model_path"], dtype=torch.bfloat16,
                                                 attn_implementation="eager", local_files_only=True).cuda().eval()
    model.requires_grad_(False)
    with gzip.open(f"results/relation_probe_transfer_seed1/{ds}/wrong_relation_routes.json.gz", "rt") as f:
        audit = json.load(f)
    predictions = live_routes(model, tok, art, [r["prompt"] for r in audit], 8)
    for r, pick in zip(audit, predictions, strict=True):
        r["native_dictionary"] = art["facts"][pick]["id"] if pick >= 0 else None
    (args.run / "live_wrong_relation.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(ds, "live dictionary false fires", sum(i >= 0 for i in predictions), "/", len(predictions), flush=True)


if __name__ == "__main__":
    main()
