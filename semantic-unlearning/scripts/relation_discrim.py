"""Is the new classifier better at telling relations of the SAME subject apart? Both routers are the deployed artifacts (seed 1, 3B);
scores are replayed on the cached block-19 states. Threshold-free: AUC of a fact's own reworded prompts against other-relation
prompts about the same subject, (a) pooled over facts, (b) within each fact, plus how many rewordings each router catches when both are
allowed the same same-subject false-fire rate, with a bootstrap over facts (paired: the same resampled facts for both)."""
import sys, json, random, torch
from pathlib import Path
ds = sys.argv[1]
src = Path("scripts/newclf_bakeoff.py").read_text().split("tok = AutoTokenizer.from_pretrained")[0]
sys.argv = ["x", "--dataset", ds]; exec(compile(src, "head", "exec"), globals())
new = torch.load(f"outputs/{ds}_multiseed_ours_c3_v1/seed1/L19/router/fact_association_embeddings.pt", map_location="cpu", weights_only=False)
def z_of(S, A):
    h = S[0]["states"][list(S[0]["layers"]).index(19)].float()
    z = (torch.nn.functional.normalize(h, dim=-1) - A["feature_mean"].float()) @ A["router_weight"].float().T + A["router_bias"].float()
    return z.masked_fill(~S[2]["eligible"].bool(), float("-inf"))
R = {"old": art, "new": new}
fi = {}
for name, A in R.items():
    ze, zn = z_of(ev, A), z_of(nu, A)
    pos = [(p["true_facts"][0], max(float(ze[i, f]) for f in p["true_facts"])) for i, p in enumerate(ev[1]) if p["should_fire"] and p["split"] != "forget" and p["true_facts"]]
    # negatives: best score over the facts that name this subject (what the router would fire on), owner = that subject's fact
    neg = [(int(max(range(N), key=lambda f: float(zn[i, f]))), float(zn[i].max())) for i, p in enumerate(nu[1]) if p["probe_type"] == "protected_subject_other_relation"]
    fi[name] = (pos, neg)
def auc(a, b):
    b = torch.tensor(b); return float(sum((float(x) > b).float().mean() + 0.5 * (x == b).float().mean() for x in a) / len(a)) if a and len(b) else float("nan")
ownfacts = sorted({f for f, _ in fi["old"][0]})
def by(name, kind): return {f: [s for g, s in fi[name][0 if kind == "p" else 1] if g == f] for f in range(N)}
print(ds, "pooled AUC", {n: round(auc([s for _, s in p], [s for _, s in q]), 3) for n, (p, q) in fi.items()}, "n", len(fi["old"][0]), len(fi["old"][1]))
# within-fact: only facts with positives and at least one other-relation prompt whose best fact is that fact's subject
pp = {n: by(n, "p") for n in fi}; nn = {n: by(n, "n") for n in fi}
sub_of = {f: facts[f]["subject"] for f in range(N)}
neg_sub = {n: {} for n in fi}
for n in fi:
    for f, s in fi[n][1]: neg_sub[n].setdefault(sub_of[f], []).append(s)
w = {n: [] for n in fi}; used = 0
for f in ownfacts:
    if all(len(pp[n][f]) and neg_sub[n].get(sub_of[f]) for n in fi):
        used += 1
        for n in fi: w[n].append(auc(pp[n][f], neg_sub[n][sub_of[f]]))
print("within-subject AUC (mean over %d facts)" % used, {n: round(sum(v) / len(v), 3) for n, v in w.items()})
random.seed(0); bs = []
for _ in range(4000):
    idx = [random.randrange(len(w["old"])) for _ in w["old"]]
    bs.append(sum(w["new"][i] - w["old"][i] for i in idx) / len(idx))
bs.sort(); print("paired difference new-old within-subject AUC: %.3f, 95%% bootstrap CI over facts [%.3f, %.3f]" % (sum(w["new"])/used - sum(w["old"])/used, bs[100], bs[3899]))
# matched false-fire rate: choose each router's cutoff on its test negatives so it edits the same share, and count rewordings caught
for tgt in (0.10, 0.24, 0.35, 0.50):
    r = {}
    for n in fi:
        negs = sorted((s for _, s in fi[n][1]), reverse=True); t = negs[min(len(negs) - 1, int(tgt * len(negs)))]
        r[n] = (round(sum(s > t for _, s in fi[n][0]) / len(fi[n][0]), 3), round(sum(s > t for s in negs) / len(negs), 3))
    print("  same-subject edited ~%d%%: rewordings caught" % (100 * tgt), r)
