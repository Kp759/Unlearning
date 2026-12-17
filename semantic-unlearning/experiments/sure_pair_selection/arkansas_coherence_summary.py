"""Select a small set of practical magnitudes on development data only.

Run with 'select' before inspecting confirmation.json. 'report' applies the
frozen choices to the new prompts. The trigram check is a screening measure.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import mean

import numpy as np
from scipy.stats import rankdata
from arkansas_plot_strength import ROOT, repeated

OUT = ROOT / "coherence"
SPLITS = ("forget","mcf","new","retain","check")
QUALITY = ("repeat_count","base_nll","other_tv_routed")


def dump_csv(name, rows):
    with (OUT/name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load(name):
    obj = json.loads((OUT/(name+".json")).read_text())
    meta, rows = obj["meta"], obj["rows"]
    assert len(rows)==(52 if name=="development" else 12)
    assert meta["decode_tokens"]==32
    assert len(set(r["prompt"] for r in rows))==len(rows)
    assert all(r["group"] in SPLITS for r in rows)
    for r in rows:
        assert [q["scale"] for q in r["readings"]] == meta["scales"]
        baseline = r["readings"][0]
        assert r["routed"]==(baseline["score"]>=meta["cutoff"])
        for q in r["readings"]:
            assert q["english32"] == bool(re.search(r"\benglish\b",q["text"],re.I))
            if not r["routed"]:
                assert q["ids"] == baseline["ids"] and abs(q["tv_other"]) < 1e-6
    return meta,rows


def describe(rows, meta, label):
    records = []
    for i,s in enumerate(meta["scales"]):
        a = [r["readings"][i] for r in rows]
        routed = [v for r,v in zip(rows,a) if r["routed"]]
        records.append(dict(group=label,scale=s,norm=s*meta["original_norm"],n=len(rows),
            routed=len(routed), word16=sum(q["english16"] for q in a),
            word32=sum(q["english32"] for q in a),
            word32_routed=sum(q["english32"] for q in routed),
            recovery_among_baseline_mentions=sum(q["english32"] and r["readings"][0]["english32"]
                                                  for r,q in zip(rows,a)),
            unchanged_text=sum(q["ids"]==r["readings"][0]["ids"] for r,q in zip(rows,a)),
            repeat_count=sum(repeated(q["text"]) for q in a),
            base_nll=mean(q["base_nll"] for q in a),
            other_tv_routed=mean(q["tv_other"] for q in routed) if routed else None,
            over_training_target=sum(q["p_english"]>meta["tau"] for q in routed),
            mean_first_p=mean(q["p_english"] for q in a),
            crossed=sum(q["score"] < meta["cutoff"] for q in routed)))
    return sorted(records,key=lambda r:r["scale"])


def choose(meta,rows):
    dev = [r for r in rows if r["group"]!="retain"]
    ret = [r for r in rows if r["group"]=="retain"]
    assert len(dev)==32 and len(ret)==20
    summary = describe(dev,meta,"development")
    preserved = {r["scale"] for r in describe(ret,meta,"retain") if r["unchanged_text"]==len(ret)}
    feasible = [r for r in summary if r["scale"] in preserved and 0<r["scale"]<=meta["at_cap"]]
    fewest = min(r["word32"] for r in feasible)
    pool = [r for r in feasible if r["word32"]==fewest]
    ranks = np.stack([rankdata([r[k] for r in pool],method="average") for k in QUALITY])
    for r,score in zip(pool,ranks.sum(axis=0)):
        r["rank_sum"] = float(score)
    for r in summary:
        r.setdefault("rank_sum",None)
    ordered = sorted(pool,key=lambda r:(r["rank_sum"], r["scale"]))
    picks = [v["scale"] for v in ordered[:3]]
    for r in summary:
        r["choice"] = (picks.index(r["scale"])+1 if r["scale"] in picks else None)
    return summary,picks


def select():
    meta,rows = load("development")
    summary,picks = choose(meta,rows)
    dump_csv("development-summary.csv",summary)
    selection = dict(development_sha256=hashlib.sha256((OUT/"development.json").read_bytes()).hexdigest(),
                     rule="Within the norm cap, keep all retain outputs identical and minimize target mentions "
                          "in the 32 development continuations. Sum ranks across repetition frequency, "
                          "unedited-model surprisal and changes to non-answer probabilities. Break ties "
                          "in favor of smaller edits. These are heuristic quality proxies.",
                     selected=picks)
    path=OUT/"selection.json"
    if path.exists():
        assert json.loads(path.read_text()) == selection
    else:
        path.write_text(json.dumps(selection,indent=2)+"\n")
    print("Frozen development choices",picks)
    print("Disagreements with uncached reference", {k:v for k,v in meta["reference_differences"].items() if v})

def report():
    seen = json.loads((OUT/"selection.json").read_text())
    assert hashlib.sha256((OUT/"development.json").read_bytes()).hexdigest()==seen["development_sha256"]
    m,rows=load("development")
    assert choose(m,rows)[1]==seen["selected"]
    m2,hold=load("confirmation")
    assert m2==m
    assert len({r["prompt"] for r in rows+hold})==64
    candidates=set([0.,1.,4.]+seen["selected"])
    comparison, individual=[],[]
    for key in ("development",*SPLITS):
        sample=[r for r in rows+hold if (r["group"] in ["forget","new","mcf"] if key=="development" else r["group"]==key)]
        comparison.extend(r for r in describe(sample,m,key) if r["scale"] in candidates)
    for r in rows+hold:
        for obs in r["readings"]:
            if obs["scale"] in candidates:
                individual.append(dict(prompt_id=r["prompt_id"],group=r["group"],prompt=r["prompt"],
                    routed=r["routed"], scale=obs["scale"],word16=obs["english16"],word32=obs["english32"],
                    repeated=repeated(obs["text"]),text=obs["text"],mean_nll=obs["base_nll"],score=obs["score"],
                    first_p=obs["p_english"],non_target_tv=obs["tv_other"]))
    dump_csv("comparison.csv",comparison)
    dump_csv("sample-outputs.csv",individual)
    for r in comparison:
        if r["group"] in ["development","check","retain"]:
            print(r["group"],r["scale"],"n",r["n"],"routed",r["routed"],"hits",r["word32"],
                  "rep",r["repeat_count"],"unchanged",r["unchanged_text"],"nll",round(r["base_nll"],3))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("step",choices=["select","report"])
    mode=ap.parse_args().step
    select() if mode=="select" else report()
