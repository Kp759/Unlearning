"""Classifier round 2 (analysis). Variants are compared on DEVELOPMENT seeds (6, 7) only; seeds 1-5 are the test seeds and are never read here.
Per dataset/seed: cached block-19 states (router_dev_v1), the paper's fit split + a 40/40 data grid + other-relation negatives, every training
prompt in a same-subject test wording (of that seed's probes) removed. Reported: test AUC of a fact's rewordings against other-relation
prompts about the same subject (pooled, and the mean over subjects), rewordings caught at equal same-subject false-fire rates, and per-fact
scores for a bootstrap over facts. Fitting never sees the probes. Writes outputs/newclf_round2_v1/<ds>_seed<s>.json.
 A0 paper's training            A1 D3c: the current new classifier (BASELINE TO BEAT)
 B  A1 + regularisation / bagging (l2 in 1e-3, 1e-2, 1e-1; 10 bootstrap fits)
 C  shared subject-centred metric model   D  A1 + 120 model-written negatives   E  A1 + hard-negative mining (3 rounds)
 The subject-centring idea as first described (subtract the subject's mean, per-fact linear probe) is an exact no-op: w.(h - m_i) only shifts
 the bias of fact i, which is refitted. It only does something when the relation read-out is SHARED across facts, so C does that instead."""
import argparse, json, random, sys, torch, re
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--root", default="outputs/router_dev_v1"); ap.add_argument("--grid", default="outputs/router_dev_grid_v1"); ap.add_argument("--out", default="outputs/newclf_round2_v1")
a0 = ap.parse_args(); torch.manual_seed(0); random.seed(0)
head = Path("scripts/newclf_bakeoff.py").read_text().split("tok = AutoTokenizer.from_pretrained")[0]
head = re.sub(r'R = Path\(f"outputs/router_diag_ours_control_v1/\{ds\}/seed1"\); LAYERS = \[[^\]]*\]', f'R = Path("{a0.root}/{a0.dataset}/seed{a0.seed}"); LAYERS = [19]', head)
head = head.replace('Path(f"outputs/router_data_grid_v1/{ds}/seed1/p40_n40/router/linear_router_dataset.json")', f'Path("{a0.grid}/{a0.dataset}/seed{a0.seed}/p40_n40/router/linear_router_dataset.json")')
sys.argv = ["newclf", "--dataset", a0.dataset, "--max-donor", "100000"]
exec(compile(head, "newclf_head", "exec"), globals())
from cache_router_states import capture_last_token_states
from linear_router import fit_linear_router as FIT, eligibility_matrix
# extra model-written negatives from the 120 grid (D): those not already in the 40 grid, no test wording
extra_neg = []
gp = Path(f"{a0.grid}/{a0.dataset}/seed{a0.seed}/p40_n120/router/linear_router_dataset.json")
if gp.exists():
    idx = {f["id"]: k for k, f in enumerate(facts)}; have = {(norm(t), f) for t, f in grid_neg}
    for r in json.loads(gp.read_text()):
        if r["split"] != "fit" or r["kind"] == "positive" or norm(r["prompt"]) in banned: continue
        extra_neg += [(r["prompt"], idx[x]) for x in (r.get("negative_for") or []) if x in idx and (norm(r["prompt"]), idx[x]) not in have]
extra_neg = [(t, f) for t, f in extra_neg if not is_test_wording(t, facts[f]["subject"])]
from collections import defaultdict
byf = defaultdict(list)
for t, i, leak in donor_rows:
    if not leak: byf[i].append(t)
base_don = {i: v[:150] for i, v in byf.items()}; pool_don = {i: v[150:550] for i, v in byf.items()}   # pool: mined from, never trained on otherwise
ginp = [(t, f) for t, f in grid_pos]; gneg = [(t, f) for t, f in grid_neg if not is_test_wording(t, facts[f]["subject"])]
texts = sorted({t for v in base_don.values() for t in v} | {t for v in pool_don.values() for t in v} | {t for t, _ in ginp + gneg + extra_neg})
tok = AutoTokenizer.from_pretrained(man["model_path"], local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(man["model_path"], dtype=torch.bfloat16, local_files_only=True).cuda().eval()
ids = [tok(t, add_special_tokens=True).input_ids for t in texts]
H = capture_last_token_states(model, ids, [19], batch_size=32, pad_id=tok.pad_token_id or tok.eos_token_id).float()[0]; pos_of = {t: k for k, t in enumerate(texts)}
el_new = eligibility_matrix(tok, texts, art["subject_patterns"], subjects=[f["subject"] for f in facts], subject_match="fuzzy"); el_new = torch.as_tensor(el_new[0] if isinstance(el_new, tuple) else el_new).bool()
del model; torch.cuda.empty_cache()
li = list(tr[0]["layers"]).index(19); norm_ = lambda h: torch.nn.functional.normalize(h.float(), dim=-1)
def states(S): return norm_(S[0]["states"][li])
def rows_of(don, use_grid=True, more=()):
    out = []
    for i in splits["fit"]:
        out.append((norm_(tr[0]["states"][li, i]), tr[2]["eligible"][i].bool(), [(f, 1) for f in pt[i]["true_facts"]] if pt[i]["should_fire"] else [(f, 0) for f in pt[i]["meta"]["negative_for"]]))
    trip = []
    if use_grid: trip += [(t, f, 1) for t, f in ginp] + [(t, f, 0) for t, f in gneg]
    trip += [(t, f, 0) for f, v in don.items() for t in v] + [(t, f, 0) for t, f in more]
    for t, f, y in trip: out.append((H[pos_of[t]], el_new[pos_of[t]], [(f, y)]))
    return out
def tens(rows):
    Q = torch.stack([r[0] for r in rows]).cuda(); el = torch.stack([r[1] for r in rows]); lab = torch.full((len(rows), N), -1, dtype=torch.long)
    for n_, (_, _, labs) in enumerate(rows):
        for f, v in labs: lab[n_, f] = v
    return Q, (el & (lab >= 0)), lab
ev_h, nu_h = states(ev), states(nu)
def scores_linear(fits):
    def sc(h): return sum(((h.cuda() - m["feature_mean"].cuda()) @ m["weight"].cuda().T + m["bias"].cuda()) for m in fits) / len(fits)
    return lambda S: sc(states(S)).cpu().masked_fill(~S[2]["eligible"].bool(), float("-inf"))
def fit_rows(rows, l2, seed=None, bag=False):
    Q, mask, lab = tens(rows); y = lab.clamp_min(0)
    if bag:
        g = torch.Generator().manual_seed(seed); w = torch.bincount(torch.randint(0, len(rows), (len(rows),), generator=g), minlength=len(rows)) > 0
        mask = mask & w[:, None]
    return FIT(Q, (y == 1).cuda(), mask.cuda(), l2=l2, device="cuda", max_iter=300)
def metric_model(rows, rank=64, steps=600):
    Q, mask, lab = tens(rows); q = norm_(Q); pos = (lab == 1) & mask.cpu(); neg = (lab == 0) & mask.cpu()
    cent = torch.stack([q[((lab[:, k] >= 0) & mask[:, k]).cuda()].mean(0) if ((lab[:, k] >= 0) & mask[:, k]).any() else torch.zeros(q.shape[1], device=q.device) for k in range(N)])
    P = torch.nn.Parameter(torch.linalg.qr(torch.randn(q.shape[1], rank, device="cuda"))[0]); tau = torch.nn.Parameter(torch.tensor(10.0, device="cuda")); b = torch.nn.Parameter(torch.zeros(N, device="cuda"))
    opt = torch.optim.AdamW([P, tau, b], lr=2e-3, weight_decay=1e-2)
    pr, pf = torch.nonzero(pos, as_tuple=True); nr, nf = torch.nonzero(neg, as_tuple=True)
    pr, pf, nr, nf = pr.cuda(), pf.cuda(), nr.cuda(), nf.cuda()
    def proto(): 
        s = torch.zeros(N, q.shape[1], device="cuda"); c = torch.zeros(N, 1, device="cuda")
        s.index_add_(0, pf, q[pr]); c.index_add_(0, pf, torch.ones(len(pf), 1, device="cuda")); return s / c.clamp_min(1) - cent
    for st in range(steps):
        Pn = torch.nn.functional.normalize(proto() @ P, dim=-1)
        def lg(r, f): return tau * (torch.nn.functional.normalize((q[r] - cent[f]) @ P, dim=-1) * Pn[f]).sum(-1) + b[f]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(lg(pr, pf), torch.ones(len(pr), device="cuda")) + torch.nn.functional.binary_cross_entropy_with_logits(lg(nr, nf), torch.zeros(len(nr), device="cuda"))
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): Pn = torch.nn.functional.normalize(proto() @ P, dim=-1); P_, b_, cent_ = P.detach(), b.detach(), cent
    def sc(S):
        h = states(S).cuda(); out = torch.stack([torch.nn.functional.normalize((h - cent_[k]) @ P_, dim=-1) @ Pn[k] for k in range(N)], 1) * float(tau) + b_
        return out.cpu().masked_fill(~S[2]["eligible"].bool(), float("-inf"))
    return sc
def report(name, scf):
    ze, zn = scf(ev), scf(nu)
    P = [(p["true_facts"][0], max(float(ze[i, f]) for f in p["true_facts"])) for i, p in enumerate(ev[1]) if p["should_fire"] and p["split"] != "forget" and p["true_facts"]]
    NEG = [(i, int(max(range(N), key=lambda f: float(zn[i, f]))), float(zn[i].max())) for i, p in enumerate(nu[1]) if p["probe_type"] == "protected_subject_other_relation"]
    sub_of = {f: norm(facts[f]["subject"]) for f in range(N)}; nb = defaultdict(list)
    for _, f, s in NEG: nb[sub_of[f]].append(s)
    per = {}
    for f in range(N):
        ps = [s for g, s in P if g == f]; ns = nb.get(sub_of[f], [])
        if ps and ns: per[f] = auc(ps, ns)
    negs = sorted((s for _, _, s in NEG), reverse=True)
    matched = {}
    for tgt in (0.10, 0.24, 0.35):
        t = negs[min(len(negs) - 1, int(tgt * len(negs)))]; matched[str(tgt)] = sum(s > t for _, s in P) / len(P)
    return {"name": name, "pooled_auc": auc([s for _, s in P], [s for _, _, s in NEG]), "within_auc": sum(per.values()) / max(1, len(per)), "n_facts": len(per), "per_fact_auc": per, "matched_caught": matched, "n_pos": len(P), "n_neg": len(NEG)}
auc = auc if "auc" in globals() else None
def auc(p, n):
    n = torch.tensor(n); return float(sum(((x > n).float() + 0.5 * (x == n).float()).sum() for x in p) / (len(p) * len(n))) if p and len(n) else float("nan")
A0 = rows_of({}, use_grid=False); A1 = rows_of(base_don)
res = []
def add(name, scf): r = report(name, scf); res.append(r); print(json.dumps({k: v for k, v in r.items() if k != "per_fact_auc"}), flush=True)
add("A0_paper", scores_linear([fit_rows(A0, 1e-4)]))
add("A1_current", scores_linear([fit_rows(A1, 1e-4)]))
for l2 in (1e-3, 1e-2, 1e-1): add(f"B_l2_{l2}", scores_linear([fit_rows(A1, l2)]))
for l2 in (1e-4, 1e-3): add(f"B_bag10_l2_{l2}", scores_linear([fit_rows(A1, l2, seed=s, bag=True) for s in range(10)]))
add("C_shared_metric_64", metric_model(A1, 64)); add("C_shared_metric_256", metric_model(A1, 256))
if extra_neg: add("D_more_model_negatives", scores_linear([fit_rows(rows_of(base_don, more=extra_neg), 1e-4)]))
# E: hard-negative mining: 3 rounds over donors that were held out of training
don = {i: list(v) for i, v in base_don.items()}; cur = A1; used = defaultdict(set)
for rnd in range(3):
    m = fit_rows(cur, 1e-4); mean, W, B = m["feature_mean"].cuda(), m["weight"].cuda(), m["bias"].cuda(); add_neg = []
    for i, pool in pool_don.items():
        pool = [t for t in pool if t not in used[i]]
        if not pool: continue
        q = norm_(H[[pos_of[t] for t in pool]]).cuda(); s = (q - mean) @ W[i] + B[i]
        top = [pool[j] for j in torch.argsort(s, descending=True)[:30].tolist()]; used[i].update(top); add_neg += [(t, i) for t in top]
    cur = rows_of(base_don, more=[(t, i) for i in used for t in used[i]]) if used else cur
    add(f"E_mined_round{rnd + 1}", scores_linear([fit_rows(cur, 1e-4)]))
Path(a0.out).mkdir(parents=True, exist_ok=True)
json.dump({"dataset": a0.dataset, "seed": a0.seed, "n": {"donors_train": sum(map(len, base_don.values())), "donor_pool": sum(map(len, pool_don.values())), "extra_model_neg": len(extra_neg), "grid_pos": len(ginp), "grid_neg": len(gneg)}, "results": res}, open(f"{a0.out}/{a0.dataset}_seed{a0.seed}.json", "w"), indent=1)
print("ROUND2_OK")
