"""Eff / Gen / Spe / PPL of every method (paper rows + inference-time baselines), mean over the
seeds found, read exactly as scripts/l16_paper_table.py reads them."""
import argparse, json, math
from pathlib import Path
from summarize_mcf_layer_sweep import collect
from l16_paper_table import metrics
ROOT = Path(__file__).resolve().parents[1]
METHODS = ("base", "ga", "gd", "npo", "rmu", "rome", "memit", "zerounlearn", "prompt", "prompt_facts", "eco", "eco_cal", "refusal_eco", "refusal_eco_cal",
           "grace", "grace_loo", "cast", "refusal_sure", "ours", "ours_alias", "genie")
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="l16_ours_v1"); ap.add_argument("--json")
ap.add_argument("--seeds", default="1,2,3,4,5"); a = ap.parse_args()
run = ROOT / "outputs" / a.tag
out = {}
for ds in ("mcf", "zsre", "mquake", "rwku"):
    print(f"\n{ds:7s} {'method':13s} n   Eff      Gen      Spe     PPL")
    for m in METHODS:
        vals = []
        for s in a.seeds.split(","):
            if not (run / ds / f"seed{s}" / m).is_dir():
                continue
            row = collect(run / ds / f"seed{s}" / m, f"{ds}/seed{s}/{m}")
            if row.get("status") == "complete":
                vals.append(metrics(ds, row))
        if not vals:
            continue
        mean = {k: sum(v[k] for v in vals if v[k] is not None) / max(1, sum(v[k] is not None for v in vals)) for k in vals[0]}
        out.setdefault(ds, {})[m] = {"n": len(vals), **mean, "per_seed": vals}
        print(f"{'':7s} {m:13s} {len(vals)} " + " ".join(f"{mean[k]:8.3f}" for k in ("Eff", "Gen", "Spe", "PPL")))
if a.json:
    Path(a.json).write_text(json.dumps(out, indent=1))
