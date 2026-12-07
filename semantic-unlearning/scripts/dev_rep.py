import json, random
OV = {k: set(map(str, v)) for k, v in json.load(open("outputs/dev_overlap.json")).items()}
for d in ("mcf", "zsre", "mquake"):
    D = []; mm = {"A0_paper": [], "A1_current": []}
    for s in (6, 7):
        r = {x["name"]: x for x in json.load(open(f"outputs/newclf_round2_v1/{d}_seed{s}.json"))["results"]}
        a, b = r["A0_paper"], r["A1_current"]
        D += [b["per_fact_auc"][f] - a["per_fact_auc"][f] for f in b["per_fact_auc"] if f in a["per_fact_auc"] and f not in OV.get(f"{d}_{s}", set())]
        for n, x in (("A0_paper", a), ("A1_current", b)): mm[n].append((round(x["pooled_auc"], 3), {k: round(v, 3) for k, v in x["matched_caught"].items()}, x["n_pos"], x["n_neg"]))
    rng = random.Random(0); bs = sorted(sum(rng.choice(D) for _ in D) / len(D) for _ in range(4000))
    print(d, "facts", len(D), "| within-subject AUC new - paper: %+.4f, 95%% CI [%+.4f, %+.4f]" % (sum(D) / len(D), bs[100], bs[3899]), "| facts better/equal/worse:", sum(x > 1e-9 for x in D), sum(abs(x) <= 1e-9 for x in D), sum(x < -1e-9 for x in D))
    print("   pooled AUC and caught at 10/24/35%% wrong edits (per seed)", mm)
