"""A two-dimensional view of the read decision, MCF seed 1, every block.

The router decides a prompt by its own probe's score alone, so in any plane whose first axis is that score
the decision boundary is one vertical line. The second axis here is the leading principal component of the
router's input (the unit-normalised block state) over the same prompts: the direction along which the
representations vary most, which the decision does not use.

Two steps:
  select   python read_plane.py select
           writes output/sure_pair_selection/read_plane_rows.json: the eval rows of the 100 forget
           paraphrases and the null rows of the 199 retain prompts, in the order of depth_seeds.load(1).
  extract  python read_plane.py extract <cache_dir> <rows.json> <out.npz>
           reads states_eval.pt and states_null.pt, checks the prompt texts, and writes for each block the
           projections on the first two principal components (pc1, pc2) and the explained variance.
"""
import json
import sys
from pathlib import Path


def select():
    import numpy as np
    from scores_numpy import readpt

    cache = readpt("outputs/margin_theory_v1/mcf/seed1/scores.pt")
    out = {}
    for sec, group in (("eval", "F"), ("null", "T")):
        rows = cache["probes"][sec]
        names = {"forget_paraphrase", "forget_atomic_gen"} if group == "F" else {"null_protected_other_relation"}
        ids = [i for i, r in enumerate(rows) if r["group"] in names and cache["eligible"][sec][i].sum() == 1]
        heads = cache["eligible"][sec][ids].argmax(1)
        if group == "F":
            ids = [i for i, h in zip(ids, heads) if h in rows[i]["true_facts"]]
        out[group] = {"section": sec, "rows": [int(i) for i in ids], "prompts": [rows[i]["prompt"] for i in ids]}
    import depth_seeds as D

    d, _ = D.load(1, "cv")
    assert len(out["F"]["rows"]) == d["F"]["distance"].shape[1] and len(out["T"]["rows"]) == d["T"]["distance"].shape[1]
    dest = Path("output/sure_pair_selection/read_plane_rows.json")
    dest.write_text(json.dumps(out))
    print("wrote", dest, {k: len(v["rows"]) for k, v in out.items()})


def extract(cache_dir, rows_path, out_path):
    import numpy as np
    import torch
    import torch.nn.functional as F

    cache_dir = Path(cache_dir)
    want = json.loads(Path(rows_path).read_text())
    feats, layers = [], None
    for group in ("F", "T"):
        sec, rows = want[group]["section"], want[group]["rows"]
        probes = json.loads((cache_dir / f"probes_{sec}.json").read_text())
        got = [probes[i]["prompt"] for i in rows]
        assert got == want[group]["prompts"], f"prompt order differs in {sec}"
        states = torch.load(cache_dir / f"states_{sec}.pt", weights_only=False)
        layers = states["layers"] if layers is None else layers
        assert list(states["layers"]) == list(layers)
        idx = torch.tensor(rows)
        feats.append(torch.stack([F.normalize(states["states"][k][idx].float(), dim=-1) for k in range(len(layers))]))
        del states
    x = torch.cat(feats, dim=1).double()  # (layers, nF + nT, d)
    nF = len(want["F"]["rows"])
    pc1, pc2, var = [], [], []
    for k in range(x.shape[0]):
        z = x[k] - x[k].mean(0, keepdim=True)
        _, s, v = torch.linalg.svd(z, full_matrices=False)
        proj = z @ v[:2].T
        pc1.append(proj[:, 0].numpy())
        pc2.append(proj[:, 1].numpy())
        var.append((s[:2] ** 2 / (s**2).sum()).numpy())
    np.savez(out_path, layers=np.array(layers), nF=nF, pc1=np.array(pc1), pc2=np.array(pc2), var=np.array(var))
    print("wrote", out_path, "layers", len(layers), "prompts", x.shape[1])


if __name__ == "__main__":
    if sys.argv[1] == "select":
        select()
    else:
        extract(*sys.argv[2:5])
