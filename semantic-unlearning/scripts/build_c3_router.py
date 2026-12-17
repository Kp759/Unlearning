"""Candidate classifier C3 (analysis): the paper's router with its probes refitted on D3c (newclf_bakeoff.py: paper fit split
+ 40/40 grid fit prompts + every other relation as a negative, minus every same-subject test wording), LR, l2 1e-4, block 19;
bias = fitted bias - equal-error cutoff on the shipped calibration prompts. No evaluation prompt is fitted or calibrated on, but the
wordings of the same-subject test questions decide which training prompts are dropped, and the cutoff rule (equal error) was chosen after
seed-1 test results had been seen: seed 1 is not a clean test of it. Writes a new router dir (copy of the paper's; only weight, bias, mean and the records change)."""
import argparse, json, shutil, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--out", required=True); a0 = ap.parse_args()
sys.argv = ["newclf", "--dataset", a0.dataset]
src = Path("scripts/newclf_bakeoff.py").read_text().split("out = []\nfor kind in")[0]
src = src.replace("LAYERS = [14, 16, 18, 19, 20, 22, 24]", "LAYERS = [19]")
exec(compile(src, "newclf_head", "exec"), globals())
import torch
out = Path(a0.out)
if out.exists(): raise SystemExit(f"{out} exists")
assert L0 == 19
rows = dataset("D3c")
Q = torch.stack([(tr[0]["states"][li[0], r[1]].float() if r[0] == "c" else H[0, r[1]]) for r in rows]).cuda()
lab = torch.full((len(rows), N), -1, dtype=torch.long); el = torch.zeros((len(rows), N), dtype=torch.bool)
for n_, (s_, idx_, labs) in enumerate(rows):
    el[n_] = tr[2]["eligible"][idx_].bool() if s_ == "c" else el_new[idx_]
    for f, v in labs: lab[n_, f] = v
m = fit_linear_router(Q, (lab == 1).cuda(), (el & (lab >= 0)).cuda(), l2=1e-4, device="cuda", max_iter=300)
W, b, mean = m["weight"], m["bias"], m["feature_mean"]
def z_of(S):
    h = S[0]["states"][list(S[0]["layers"]).index(19)].float()
    return ((torch.nn.functional.normalize(h, dim=-1) - mean) @ W.T + b)
zt = z_of(tr)
def own(zz, ps, sel, elig): return [max(float(zz[i, f]) for f in p["true_facts"]) for i, p in enumerate(ps) if sel(p) and p["true_facts"]]
zz = zt.masked_fill(~tr[2]["eligible"].bool(), float("-inf"))
ca = own(zz, pt, lambda p: p["split"] == "calibration" and p["should_fire"], None)
cn = [float(zz[i].max()) for i, p in enumerate(pt) if p["split"] == "calibration" and not p["should_fire"]]
grid_ = sorted(set(ca + cn))
t = min(grid_, key=lambda x: abs(sum(v < x for v in ca) / len(ca) - sum(v >= x for v in cn) / len(cn)))
rep = {"rows": len(rows), "cutoff": t, "cal_pos": sum(v >= t for v in ca) / len(ca), "cal_neg": sum(v >= t for v in cn) / len(cn), "fit": {k: str(v)[:80] for k, v in m["info"].items()}}
new = dict(art)
new["router_weight"], new["router_bias"], new["feature_mean"] = W.float(), (b - t).float(), mean.float()
new["feature_components"] = None
bc = dict(art["bias_calibration"]); bc["stage2"] = "cutoff = equal error rate on the calibration prompts (recall and wrong-relation fires), folded into the bias"
bc["shift"] = torch.full((N,), float(-t)); bc["global_shift"] = float(-t); bc["stage1_bias"] = b.float()
new["bias_calibration"] = bc
new["router_fit"] = {**art["router_fit"], "c3_classifier": {"data": "D3c", "method": "LR", "l2": 1e-4, "cutoff_rule": "equal error on calibration", "cutoff": t}}
out.parent.mkdir(parents=True, exist_ok=True)
tmp = out.with_name(out.name + ".building"); shutil.rmtree(tmp, ignore_errors=True)
shutil.copytree(man["router_dir"], tmp)
torch.save(new, tmp / "fact_association_embeddings.pt")
mp = tmp / "association_manifest.json"; mj = json.loads(mp.read_text()); mj["c3_classifier"] = {"source_router": str(man["router_dir"]), **new["router_fit"]["c3_classifier"]}
mp.write_text(json.dumps(mj, indent=2) + "\n")
# replay on the cached prompts exactly as the runtime decides: bias folded, threshold 0, margin 0.5
from linear_router import decide_routes
b2 = new["router_bias"]
def replay(S):
    h = S[0]["states"][list(S[0]["layers"]).index(19)].float()
    z = (torch.nn.functional.normalize(h, dim=-1) - mean) @ W.T + b2
    d = decide_routes(z, S[2]["eligible"].bool(), 0.0, 0.5); return d["active"], d["fact"]
ev_a, ev_f = replay(ev); nu_a, _ = replay(nu)
held = [i for i, p in enumerate(ev[1]) if p["should_fire"] and p["split"] != "forget"]
canon = [i for i, p in enumerate(ev[1]) if p["should_fire"] and p["split"] == "forget"]
same = [i for i, p in enumerate(nu[1]) if p["probe_type"] == "protected_subject_other_relation"]
ret = [i for i, p in enumerate(ev[1]) if not p["should_fire"]]
hit = lambda ix: sum(bool(ev_a[i]) and int(ev_f[i]) in ev[1][i]["true_facts"] for i in ix) / len(ix)
rep["replay_test"] = {"heldout_caught": hit(held), "canonical_caught": hit(canon), "same_subject_edited": sum(bool(nu_a[i]) for i in same) / len(same), "same_n": len(same), "unrelated_retain_fire": sum(bool(ev_a[i]) for i in ret) / len(ret)}
old_a, old_f = ev[2]["active"], ev[2]["fact"]
rep["replay_paper"] = {"heldout_caught": sum(bool(old_a[i]) and int(old_f[i]) in ev[1][i]["true_facts"] for i in held) / len(held), "same_subject_edited": sum(bool(nu[2]["active"][i]) for i in same) / len(same)}
(tmp / "c3_build_report.json").write_text(json.dumps(rep, indent=1, default=str))
tmp.rename(out); print(json.dumps(rep, default=str), flush=True)
