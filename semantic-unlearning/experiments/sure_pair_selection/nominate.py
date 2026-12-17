"""Freeze layer choices using only Llama-3.2-3B MCF seed 1. No test results are read."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
OUT = Path("output/sure_pair_selection")
BASE = (19, 16)
COMMON = [(r, w) for r in range(16, 28) for w in (16, 19) if w <= r]
FULL = [(r, w) for r in range(28) for w in range(20) if w <= r]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        file = csv.DictWriter(stream, fieldnames=list(rows[0]))
        file.writeheader()
        file.writerows(rows)


def tail(x, weight, right):
    """Mean of weight times an indicator, using a moment-matched Gaussian."""
    if weight.sum() == 0:
        return 0.0
    mu = np.average(x, weights=weight)
    sd = np.sqrt(np.average((x - mu) ** 2, weights=weight))
    if sd <= 1e-12:
        return np.mean(weight * ((x >= 0) if right else (x < 0)))
    return weight.mean() * ndtr((mu if right else -mu) / sd)


def measure(z, pairs, ids):
    """All prompts from the same fact stay together. Estimates average over prompts."""
    i = np.isin(z['F_head'], ids)
    j = np.isin(z['T_head'], ids)
    base = z['base'][i]
    rows = {}
    for r, w in pairs:
        f, t = z['F'][r, i], z['T'][r, j]
        edited, d = z['edited'][w, i], z['tv'][w, j]
        gain = np.maximum(base-edited, 0)
        harm = np.maximum(edited-base, 0)
        oracle = np.minimum(base, edited).mean()
        L = np.where(f >= 0, edited, base).mean()
        D = (d * (t >= 0)).mean()
        assert abs(L - oracle - (gain*(f < 0)).mean() - (harm*(f >= 0)).mean()) < 1e-12
        rows[r,w] = dict(R=r, W=w, emp_L=L, emp_D=D,
            gauss_L=oracle + tail(f, gain, False) + tail(f, harm, True),
            gauss_D=tail(t, d, True),
            unweighted_L=oracle + gain.mean()*tail(f, np.ones_like(f), False)
                         + harm.mean()*tail(f, np.ones_like(f), True),
            unweighted_D=d.mean()*tail(t, np.ones_like(t), True),
            top1=(z['flip'][w, j]*(t >= 0)).mean(),
            gamma=(f.mean()-t.mean()) / (f.std()+t.std()))
    return rows


def choose(rows, method):
    """Model-specific cap equals that method's own predicted incumbent cost."""
    L, D = method + '_L', method + '_D'
    feasible = [p for p in rows if rows[p][D] <= rows[BASE][D]]
    return min(feasible, key=lambda p: (rows[p][L], rows[p][D], p))


def extract():
    root = Path('output/sure_relation_margin_seed1')
    score = root / 'sigma_scores.npz'
    costs = root / 'write_tv.json'
    fixed = Path("output/sure_fixed_cutoff_seed1/fixed_data.npz")
    data = np.load(fixed, allow_pickle=False)
    z = np.load(score, allow_pickle=False)
    cost = json.loads(costs.read_text())
    assert cost['prompts_sha256'] == str(z['hash'])
    np.testing.assert_array_equal(data['forget'], z['F'][19])
    np.testing.assert_array_equal(data['retain'], z['T'][19])
    np.testing.assert_allclose(data['tv'], [r['tv'] for r in cost['layers']])
    assert [r['w'] for r in cost['layers']] == list(range(20))
    return dict(F=z['F'], T=z['T'], F_head=z['F_head'], T_head=z['T_head'],
                base=data['base'], edited=data['edited'], tv=data['tv'],
                flip=np.array([r['changed'] for r in cost['layers']])), {
                    p.name:sha(p) for p in [fixed, score, costs]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    archive = OUT/'development.npz'
    provenance = OUT/'development_inputs.json'
    if not archive.exists():
        z, hashes = extract()
        np.savez_compressed(archive, **z)
        provenance.write_text(json.dumps(hashes, indent=2)+'\n')
    with np.load(archive, allow_pickle=False) as d:
        z = dict(d)
    heads = np.unique(z['F_head'])
    assert len(heads)==50 and len(COMMON)==21 and len(FULL)==370
    rows = measure(z, FULL, heads)
    write_csv(OUT/'development_grid.csv', list(rows.values()))
    methods = ('gauss','emp','unweighted')
    pred = {m: choose({p:rows[p] for p in COMMON}, m) for m in methods}
    plan = dict(model='Llama-3.2-3B-Instruct', development='MCF seed 1',
                test_seeds=[2,3,4,5], tests=['mcf','zsre','mquake'], control=BASE,
                rule='minimize predicted leakage subject to predicted TV <= incumbent TV',
                pairs=COMMON, predictions=pred, source_sha=sha(Path(__file__)),
                dev_grid_sha=sha(OUT/'development_grid.csv'), protocol_sha=sha(HERE/'protocol.md'))
    encoded = json.dumps(plan, indent=2, allow_nan=False)+'\n'
    dest = OUT/'nomination.json'
    if dest.exists():
        assert json.loads(dest.read_text()) == json.loads(encoded), 'Frozen selection changed'
    else:
        dest.write_text(encoded)
    print(sha(dest), pred)
    fold = np.random.default_rng(20261216).permutation(len(heads)) % 5
    out=[]
    for k in range(5):
        fit = measure(z, FULL, heads[fold!=k])
        test = measure(z, FULL, heads[fold==k])
        for pool in (COMMON, FULL):
            best = choose({p:test[p] for p in pool}, 'emp')
            for method in ('incumbent', *methods):
                picked = BASE if method=='incumbent' else choose({p:fit[p] for p in pool},method)
                a=test[picked]
                out.append(dict(pool=len(pool),fold=k, method=method, R=picked[0], W=picked[1],
                                test_L=a['emp_L'], test_D=a['emp_D'], test_flip=a['top1'],
                                excess_D=a['emp_D']-test[BASE]['emp_D'],
                                L_minus_best=a['emp_L']-test[best]['emp_L'],
                                best_R=best[0],best_W=best[1]))
    write_csv(OUT/'development_folds.csv', out)


if __name__ == '__main__':
    main()
