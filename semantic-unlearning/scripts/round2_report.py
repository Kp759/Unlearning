import json, random
from pathlib import Path
S = ("mcf", "zsre", "mquake", "rwku"); seeds = (6, 7)
OV = {k: set(map(str, v)) for k, v in json.load(open("outputs/dev_overlap.json")).items()}   # practice facts whose subject is in test seeds 1-5: dropped
runs = {(d, s): json.load(open(f"outputs/newclf_round2_v1/{d}_seed{s}.json")) for d in S for s in seeds if Path(f"outputs/newclf_round2_v1/{d}_seed{s}.json").exists()}
print("finished:", sorted(runs)); 
for d in S:
    names = {}
    for (dd, s), r in runs.items():
        if dd != d: continue
        for x in r["results"]: names.setdefault(x["name"], {})[s] = x
    print(f"\n== {d} (within-subject AUC; pooled AUC; rewordings caught when ~24% of same-subject questions are wrongly edited)")
    base = names.get("A1_current", {})
    for n, by in names.items():
        if len(by) < 1: continue
        keep = {s: {f: v for f, v in x["per_fact_auc"].items() if f not in OV.get(f"{d}_{s}", set())} for s, x in by.items()}
        wa = [sum(k.values()) / max(1, len(k)) for k in keep.values()]; pa = [x["pooled_auc"] for x in by.values()]; m = [x["matched_caught"]["0.24"] for x in by.values()]
        line = f"  {n:24s} within " + "/".join(f"{v:.3f}" for v in wa) + f" mean {sum(wa)/len(wa):.3f} (disjoint facts {sum(len(k) for k in keep.values())}) | ALL-fact pooled mean {sum(pa)/len(pa):.3f} | caught@24% mean {sum(m)/len(m):.3f}"
        # paired bootstrap over facts of both seeds together, against A1
        if n not in ("A1_current",) and set(by) == set(base):
            diffs = []
            for s, x in by.items():
                b = base[s]["per_fact_auc"]; diffs += [x["per_fact_auc"][f] - b[f] for f in keep[s] if f in b]
            if diffs:
                rng = random.Random(0); bs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(4000))
                line += f" | vs A1 {sum(diffs)/len(diffs):+.4f} [{bs[100]:+.4f}, {bs[3899]:+.4f}]"
        print(line)
