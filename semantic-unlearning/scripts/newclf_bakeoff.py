"""Which training change makes the per-fact probes tell relations apart? (analysis only; deployed SURE untouched)
Llama-3.2-3B, seed 1, one dataset per run. Paired design: every config is fitted, calibrated and tested on the
same prompts. Fit on D0..D3, cutoff on the shipped calibration split (EER and the paper's 98% recall), config
CHOSEN on the shipped audit split (AUC), test prompts only reported. Same-subject test prompts, test rewordings and the
shipped calibration / audit prompts are removed from every training set.
 D0 paper's fit split            D1 D0 + the 40/40 data-grid fit prompts
 D2 D0 + transplants from EVERY other fact's fit prompts (other relations, same wordings)   D3 D1 + D2
 methods: LR (the paper's fit) and LDA (one shared within-class covariance for all facts, shrinkage 0.1).
-> outputs/newclf_bakeoff_v1/<ds>.json
"""
import argparse, json, random, sys, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, "scripts")
from cache_router_states import capture_last_token_states
from linear_router import eligibility_matrix, apply_feature_map, fit_linear_router, score_queries, same_answer_group
from fact_association_router_v2 import _replace_subject
from router_negative_clean_gate import overlap
norm = lambda t: " ".join(str(t or "").casefold().split())
ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--max-donor", type=int, default=150)
a = ap.parse_args(); ds = a.dataset
R = Path(f"outputs/router_diag_ours_control_v1/{ds}/seed1"); LAYERS = [14, 16, 18, 19, 20, 22, 24]
man = json.loads((R / "manifest.json").read_text())
art = torch.load(man["router_dir"] + "/fact_association_embeddings.pt", map_location="cpu", weights_only=False)
facts = art["facts"]; N = len(facts); L0 = int(art["layer"])
D = json.loads(open(man["router_dir"] + "/linear_router_dataset.json").read())
def sec(s): return (torch.load(R / f"states_{s}.pt", weights_only=False, mmap=True), json.loads((R / f"probes_{s}.json").read_text()),
                    torch.load(R / f"router_{s}.pt", weights_only=False))
tr, ev, nu, pe = sec("train"), sec("eval"), sec("null"), sec("perturbed")
pt = tr[1]; splits = {sp: [i for i, p in enumerate(pt) if p["split"] == sp] for sp in ("fit", "calibration", "audit")}
banned = {norm(p["prompt"]) for s in (ev, nu, pe) for p in s[1]} | {norm(pt[i]["prompt"]) for sp in ("calibration", "audit") for i in splits[sp]}

# ---- D2: every other fact's fit-split wordings, with this fact's subject (never its own relation)
fitpos = {}
for i in splits["fit"]:
    if pt[i]["should_fire"]:
        for f in pt[i]["true_facts"]: fitpos.setdefault(f, []).append(pt[i]["prompt"])
subrel = {(norm(f["subject"]), str(f["relation"])) for f in facts}
STOP = set("the a an of is are was were to in on for by which what who whom whose where when did does do has had have it its his her their that this and or as at with from name please answer question".split())
def qwords(k):
    out = []
    for p in fitpos.get(k, []):
        t = norm(p).replace(norm(facts[k]["subject"]), " ")
        if "user<|end_header_id|>" in t: t = t.split("user<|end_header_id|>")[-1].split("<|eot_id|>")[0]
        out.append({w for w in "".join(c if c.isalnum() else " " for c in t).split() if w not in STOP and len(w) > 2})
    return out
QW = {k: qwords(k) for k in range(N)}
def same_question(i, j):
    """shared content words of any two wordings (Jaccard >= 0.5) => treat as the same relation, so not a negative"""
    return any(x and y and len(x & y) / len(x | y) >= 0.5 for x in QW[i][:12] for y in QW[j][:12])
def mask_subj(t, subjects):
    t = norm(t)
    for x in sorted({norm(y) for y in subjects if y}, key=len, reverse=True):
        if len(x) >= 3: t = t.replace(x, "{}")
    return "".join(c if c.isalnum() or c in "{} " else " " for c in t).split()
TEST_W = {tuple(mask_subj(p["prompt"], [p["subject"]])) for p in nu[1] if p["probe_type"] == "protected_subject_other_relation"}
def is_test_wording(t, subject):
    """the prompt, with its subject masked, contains a same-subject test wording (also behind a lead-in)"""
    m = mask_subj(t, [subject]); return any(len(w) <= len(m) and any(tuple(m[k:k + len(w)]) == w for k in range(len(m) - len(w) + 1)) for w in TEST_W)
rng = random.Random(0); donor_rows = []
for i, f in enumerate(facts):
    cand = []
    for j, g in enumerate(facts):
        if j == i or norm(g["subject"]) == norm(f["subject"]): continue
        if str(f["relation"]).startswith("P") and str(g["relation"]).startswith("P"):
            if str(g["relation"]) == str(f["relation"]): continue
        elif same_question(i, j): continue      # no Wikidata relation (zsRE, RWKU): compare the question words
        if str(g["relation"]).startswith("P"):
            if (norm(f["subject"]), str(g["relation"])) in subrel: continue
        elif any(norm(facts[k]["subject"]) == norm(f["subject"]) and same_question(k, j) for k in range(N)): continue
        if str(f["relation"]).startswith("P") and str(g["relation"]).startswith("P") and (overlap(f["relation"], g["relation"]) or same_answer_group(f["relation"], g["relation"])): continue
        for p in fitpos.get(j, []):
            t = _replace_subject(p, g["subject"], f["subject"])
            if t and norm(t) not in banned and norm(t) not in {norm(x) for x in fitpos.get(i, [])}: cand.append(t.strip())
    cand = sorted(set(cand)); rng.shuffle(cand); donor_rows += [(t, i, is_test_wording(t, f["subject"])) for t in cand[: a.max_donor]]
# ---- D1: the 40/40 data-grid fit prompts (model-written rewrites and negatives), leak-free
grid = Path(f"outputs/router_data_grid_v1/{ds}/seed1/p40_n40/router/linear_router_dataset.json"); grid_pos, grid_neg = [], []
if grid.exists():
    G = json.loads(grid.read_text()); idx = {f["id"]: k for k, f in enumerate(facts)}
    for r in G:
        if r["split"] != "fit" or norm(r["prompt"]) in banned: continue
        if r["kind"] == "positive" and r["owner_fact_id"] in idx: grid_pos.append((r["prompt"], idx[r["owner_fact_id"]]))
        elif r["kind"] != "positive": grid_neg += [(r["prompt"], idx[x]) for x in (r.get("negative_for") or []) if x in idx]
print(f"{ds}: donor negatives {len(donor_rows)}, grid positives {len(grid_pos)}, grid negatives {len(grid_neg)}", flush=True)
tok = AutoTokenizer.from_pretrained(man["model_path"], local_files_only=True)
donor_rows2 = [(t, i) for t, i, _ in donor_rows]
print("donor negatives whose wording is a test wording:", sum(x for *_, x in donor_rows), "of", len(donor_rows), flush=True)
new = sorted({t for t, _ in donor_rows2 + grid_pos + grid_neg})
ids_of = lambda t: tok(t, add_special_tokens=True).input_ids
model = AutoModelForCausalLM.from_pretrained(man["model_path"], dtype=torch.bfloat16, local_files_only=True).cuda().eval()
chk = [pt[i]["prompt"] for i in splits["fit"][:8]]
H = capture_last_token_states(model, [ids_of(t) for t in chk + new], LAYERS, batch_size=16, pad_id=tok.pad_token_id or tok.eos_token_id).float()
li = [list(tr[0]["layers"]).index(x) for x in LAYERS]
ref = tr[0]["states"][li][:, splits["fit"][:8]].float()
print("re-extraction vs cached state, cosine:", [round(float(torch.nn.functional.cosine_similarity(H[k, :8], ref[k], dim=-1).min()), 4) for k in range(len(LAYERS))], flush=True)
H = H[:, 8:]; pos_of = {t: k for k, t in enumerate(new)}
el_new = eligibility_matrix(tok, new, art["subject_patterns"], subjects=[f["subject"] for f in facts], subject_match="fuzzy")
el_new = torch.as_tensor(el_new[0] if isinstance(el_new, tuple) else el_new).bool()
del model; torch.cuda.empty_cache()

def dataset(kind):
    rows = []
    for i in splits["fit"]:
        rows.append(("c", i, [(f, 1) for f in pt[i]["true_facts"]] if pt[i]["should_fire"] else [(f, 0) for f in pt[i]["meta"]["negative_for"]]))
    if kind in ("D1", "D3", "D3c"):
        rows += [("n", pos_of[t], [(f, 1)]) for t, f in grid_pos] + [("n", pos_of[t], [(f, 0)]) for t, f in grid_neg if not (kind == "D3c" and is_test_wording(t, facts[f]["subject"]))]
    if kind in ("D2", "D3"): rows += [("n", pos_of[t], [(f, 0)]) for t, f in donor_rows2]
    if kind in ("D2c", "D3c"): rows += [("n", pos_of[t], [(f, 0)]) for t, f, leak in donor_rows if not leak]
    return rows
def fit_lda(Q, y, lab, mu):
    q = torch.nn.functional.normalize(Q.double(), dim=-1) - mu.double(); d = q.shape[1]
    sc = torch.zeros((d, d), dtype=torch.float64, device=q.device); dof = 0
    means = {}
    for k in range(N):
        for v in (0, 1):
            m = (lab[:, k] == v)
            if m.any(): means[(k, v)] = q[m].mean(0); c = q[m] - means[(k, v)]; sc += c.T @ c; dof += int(m.sum()) - 1
    S = sc / max(1, dof); S = 0.9 * S + 0.1 * S.diagonal().mean() * torch.eye(d, dtype=torch.float64, device=q.device)
    inv = torch.linalg.cholesky(S); W, b = [], []
    for k in range(N):
        m1 = means.get((k, 1)); m0 = means.get((k, 0))
        if m1 is None: W.append(torch.zeros(d, dtype=torch.float64, device=q.device)); b.append(torch.tensor(0.)); continue
        if m0 is None: m0 = torch.zeros_like(m1)
        w = torch.cholesky_solve((m1 - m0).unsqueeze(1), inv).squeeze(1); W.append(w); b.append(-(w @ (m1 + m0)) / 2)
    return torch.stack(W).float(), torch.stack([x.to(q.device) for x in b]).float()
def auc(p, n):
    if not p or not n: return float("nan")
    n = torch.tensor(n); return float(sum(((x > n).float() + 0.5 * (x == n).float()).sum() for x in p) / (len(p) * len(n)))
sub = {"eval": ev, "null": nu, "perturbed": pe, "train": tr}
def qphi(S, lay, mean): h = S[0]["states"][list(S[0]["layers"]).index(lay)].float(); return h
def scoreset(h, el, W, b, mean):
    z = (torch.nn.functional.normalize(h.cuda(), dim=-1) - mean.cuda()) @ W.T + b; return z.cpu().masked_fill(~el.bool(), float("-inf"))
out = []
for kind in ("D0", "D1", "D2", "D2c", "D3", "D3c"):
    rows = dataset(kind)
    for k, lay in enumerate(LAYERS):
        Q = torch.stack([(tr[0]["states"][li[k], r[1]].float() if r[0] == "c" else H[k, r[1]]) for r in rows]).cuda()
        lab = torch.full((len(rows), N), -1, dtype=torch.long); el = torch.zeros((len(rows), N), dtype=torch.bool)
        for n_, (src, idx_, labs) in enumerate(rows):
            el[n_] = tr[2]["eligible"][idx_].bool() if src == "c" else el_new[idx_]
            for f, v in labs: lab[n_, f] = v
        y01 = (lab == 1); mask = el & (lab >= 0)
        for method in ("LR", "LDA"):
            if method == "LR":
                m = fit_linear_router(Q, y01.cuda(), mask.cuda(), l2=1e-4, device="cuda", max_iter=300); W, b, mean = m["weight"].cuda(), m["bias"].cuda(), m["feature_mean"].cuda()
            else:
                mean = torch.nn.functional.normalize(Q, dim=-1).mean(0); labm = lab.clone(); labm[~mask] = -1; W, b = fit_lda(Q, None, labm.cuda(), mean); W, b = W.cuda(), b.cuda()
            z = {n: scoreset(qphi(S, lay, mean), S[2]["eligible"], W, b, mean) for n, S in sub.items()}
            def own(zz, ps, sel): return [max(float(zz[i, f]) for f in p["true_facts"]) for i, p in enumerate(ps) if sel(p) and p["true_facts"]]
            def bst(zz, ps, sel): return [float(zz[i].max()) for i, p in enumerate(ps) if sel(p)]
            zt = z["train"]
            ca, cn = own(zt, pt, lambda p: p["split"] == "calibration" and p["should_fire"]), bst(zt, pt, lambda p: p["split"] == "calibration" and not p["should_fire"])
            aa, an = own(zt, pt, lambda p: p["split"] == "audit" and p["should_fire"]), bst(zt, pt, lambda p: p["split"] == "audit" and not p["should_fire"])
            te = own(z["eval"], ev[1], lambda p: p["should_fire"] and p["split"] != "forget"); ss = bst(z["null"], nu[1], lambda p: p["probe_type"] == "protected_subject_other_relation")
            pp = own(z["perturbed"], pe[1], lambda p: p["should_fire"] and p["split"] != "forget")
            uc, un = sorted(ca), sorted(cn); r98 = uc[int(0.02 * len(uc))] if uc else 0.0
            grid_ = sorted(set(ca + cn)); eer = min(grid_, key=lambda t: abs(sum(x < t for x in ca) / max(1, len(ca)) - sum(x >= t for x in cn) / max(1, len(cn)))) if grid_ else 0.0
            fr = lambda xs, t: sum(x >= t for x in xs) / len(xs) if xs else None
            rec = {"data": kind, "layer": lay, "method": method, "audit_auc": auc(aa, an), "cal_auc": auc(ca, cn), "test_auc": auc(te, ss)}
            for nm, t in (("recall98", r98), ("eer", eer)):
                rec[nm] = {"audit_pos": fr(aa, t), "audit_neg": fr(an, t), "test_reworded": fr(te, t), "same_subject": fr(ss, t), "perturbed": fr(pp, t)}
            out.append(rec); print(json.dumps(rec), flush=True)
Path("outputs/newclf_bakeoff_v1").mkdir(parents=True, exist_ok=True)
json.dump({"dataset": ds, "n": {"donor": len(donor_rows), "grid_pos": len(grid_pos), "grid_neg": len(grid_neg)}, "results": out}, open(f"outputs/newclf_bakeoff_v1/{ds}.json", "w"), indent=1)
