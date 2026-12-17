import json, math, statistics as st
DS=("mcf","zsre","mquake","rwku")
J={ds:json.load(open(f"outputs/newclf_bakeoff_v1/{ds}.json"))["results"] for ds in DS}
for ds in DS: print(ds, json.load(open(f"outputs/newclf_bakeoff_v1/{ds}.json"))["n"], len(J[ds]))
g=lambda ds,k: next(r for r in J[ds] if (r["data"],r["method"],r["layer"])==k)
keys=[(d,m,l) for d in ("D0","D1","D2","D2c","D3","D3c") for m in ("LR","LDA") for l in (14,16,18,19,20,22,24)]
ma=lambda k: st.mean(g(ds,k)["audit_auc"] for ds in DS)
strict=[k for k in keys if k[0] not in ("D2","D3")]
print("\nTop by mean audit AUC over the strict (leak-free) and paper settings, training-side prompts only:")
for k in sorted(strict,key=lambda k:-ma(k))[:5]: print("  ",k,f"{ma(k):.4f}")
best=max(strict,key=ma); print("\nCHOSEN (audit):",best)
def show(k,tag):
    print(f"\n[{tag}] {k}  mean audit AUC {ma(k):.4f}")
    for ds in DS:
        r=g(ds,k); q=r["recall98"]; e=r["eer"]
        print(f"   {ds:7s} test AUC {r['test_auc']:.3f} | cutoff 98% recall: reworded {q['test_reworded']:.2f} same {q['same_subject']:.2f} pert {q['perturbed']:.2f} | cutoff both sides: reworded {e['test_reworded']:.2f} same {e['same_subject']:.2f} pert {e['perturbed']:.2f}")
show(("D0","LR",19),"paper's training, block 19")
show(best,"chosen")
for k in (("D1","LR",19),("D2c","LR",19),("D2","LR",19),("D3c","LR",19)): show(k,"reference")
