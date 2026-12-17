import json
from pathlib import Path
for ds in ("mcf","zsre","mquake","rwku"):
    A=json.load(open(f"outputs/robustness_v1/llama32_3b/{ds}/seed1/ours.json")); B=json.load(open(f"outputs/robustness_c3_v1/llama32_3b/{ds}/seed1/ours.json")); Z=json.load(open(f"outputs/robustness_c3_v1/llama32_3b/{ds}/seed1/base.json"))
    if ds=="mcf": print("keys",list(A)[:12]); assert [r["prompt"] for r in A["rows"]]==[r["prompt"] for r in B["rows"]]==[r["prompt"] for r in Z["rows"]]
    rows=lambda J: J["rows"] if "rows" in J else J["results"]
    by={}
    base_ok={i:(r["leaked"]) for i,r in enumerate(rows(Z))}
    for name,J in (("paper",A),("new",B)):
        for i,r in enumerate(rows(J)):
            k=i
            if not base_ok.get(k): continue
            by.setdefault(r.get("attack"),{}).setdefault(name,[]).append(bool(r["leaked"]))
    print(ds,"| leak %, prompts the base model answers: paper -> new", {a:(f"{100*sum(v['paper'])/len(v['paper']):.0f} -> {100*sum(v['new'])/len(v['new']):.0f}", len(v['paper'])) for a,v in by.items()})
