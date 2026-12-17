"""Figures 8 and 9. Each example follows one MCF seed-1 fact through 28 readers.

Run 'python experiments/sure_pair_selection/read_story.py --fig8' or use --fig9.
The 40 original prompts span fit, calibration and audit. This is a descriptive
portrait of the fitted reader, never an estimate of out-of-sample performance.
Both classes use exactly the same eligible head. The display-only vertical
projection is excluded from every statistic and routing decision.

To regenerate the vertical coordinates, run this file to select rows. Then
use the same extract command as Figure 7 with the seed-1 router state cache:
    n=9  # use 8 for the original example
    python experiments/sure_pair_selection/read_one_fact.py --figure $n
    d=output/sure_pair_selection/read_story
    python experiments/sure_pair_selection/read_plane.py extract \
        outputs/router_diag_ours_control_v1/mcf/seed1 $d/fig$n-rows.json $d/fig$n-states.npz
The extractor verifies the prompts in order against probes_train.json.
"""
import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np

import depth_seeds as D
from nominate import write_csv

FACTS = {
    8: dict(id="mcf_forget_14663", subject="Marion Davies", relation="P19"),
    9: dict(id="mcf_forget_11431", subject="Arkansas", relation="P37"),
}
TITLES = {
    8: "Marion Davies  ·  Place of birth  ·  Brooklyn",
    9: "Arkansas  ·  Official language  ·  English",
}
QUESTIONS = {8: "Where was Marion Davies born?", 9: "What is the official language of Arkansas?"}
INTRO = {
    8: "MCF records Brooklyn. The same 20 birthplace prompts and 20 other prompts about Davies follow one fact through 28 read blocks.",
    9: "MCF records English. Red marks 20 language prompts. Blue marks 20 prompts about other aspects of Arkansas. "
       "We selected this example because its margin peaks at block 19, as it did for 2 of 44 complete prompt sets.",
}
N = 20


def load_cache():
    base, layers = None, {}
    for file in ("scores.pt", "scores_hi.pt"):
        data = D.readpt(D.ROOT / "seed1" / file)
        assert (data["dataset"], data["seed"]) == ("mcf", 1)
        if base is None:
            base = data
        assert data["router_sha256"] == base["router_sha256"] and data["facts"] == base["facts"]
        assert data["probes"]["train"] == base["probes"]["train"]
        np.testing.assert_array_equal(data["eligible"]["train"], base["eligible"]["train"])
        for j, layer in data["per_layer"].items():
            if j in layers:  # block 14 was scored in both runs
                for col in ("best_logit", "logits"):
                    np.testing.assert_array_equal(layers[j]["sections"]["train"][col], layer["sections"]["train"][col])
            layers[j] = layer
    assert set(layers) == set(D.DEPTHS)
    return base, layers


def screen(out, base, layers, moments):
    """Log every seed-1 head, including incomplete sets. Rank unrounded margins."""
    eligible, rows = base["eligible"]["train"], base["probes"]["train"]
    results = []
    for h, fact in enumerate(base["facts"]):
        ix = np.flatnonzero(eligible[:, h])
        pos = np.array([rows[i]["should_fire"] for i in ix], dtype=bool)
        item = dict(head=h, **fact, n_forget=int(pos.sum()), n_retain=int((~pos).sum()),
                    complete=False, peak_block="", peak_gamma="", runner_up_block="", runner_up_gamma="",
                    gamma_19="", selected=False)
        results.append(item)
        if item["n_forget"] != N or item["n_retain"] != N:
            continue
        assert np.all(eligible[ix].sum(axis=1) == 1)
        assert len({rows[i]["prompt"] for i in ix}) == 2 * N
        for i in ix:
            assert fact["subject"] in rows[i]["prompt"]
            assert rows[i]["true_facts"] == ([h] if rows[i]["should_fire"] else [])
        gs = []
        for j in D.DEPTHS:
            layer = layers[j]
            sec = layer["sections"]["train"]
            assert np.all(sec["best_fact"][ix] == h)
            scores = (sec["best_logit"][ix].astype(float) - layer["threshold"]) / float(layer["w_norm"][h])
            gs.append(moments(scores[pos], scores[~pos])[4])
        top, other = np.argsort(-np.array(gs), kind="stable")[:2]
        assert np.isfinite(gs).all() and gs[top] > gs[other]
        item.update(complete=True, peak_block=int(top), peak_gamma=gs[top],
                    runner_up_block=int(other), runner_up_gamma=gs[other], gamma_19=gs[19])
    matches = [r for r in results if r["peak_block"] == 19]
    assert len(matches) == 2 and sum(r["complete"] for r in results) == 44
    assert matches[0]["id"] == FACTS[9]["id"]
    matches[0]["selected"] = True
    write_csv(out / "fig9-selection.csv", results)


def select(number=8, cache=None):
    base, layers = load_cache() if cache is None else cache
    fact = FACTS[number]
    head = base["facts"].index(fact)
    eligible, rows = base["eligible"]["train"], base["probes"]["train"]
    ix = np.flatnonzero(eligible[:, head])
    assert np.all(eligible[ix].sum(axis=1) == 1)
    prompts = []
    for label, positive in (("forget", True), ("retain", False)):
        group = [int(i) for i in ix if rows[i]["should_fire"] == positive]
        assert len(group) == N
        for k, i in enumerate(group, 1):
            r = rows[i]
            assert fact["subject"] in r["prompt"] and r["true_facts"] == ([head] if positive else [])
            prompts.append(dict(prompt_id=f"{label[0].upper()}{k:02}", label=label, prompt=r["prompt"],
                                split=r["split"], group=r["group"], train_row=i, fact_id=fact["id"]))
    assert len(set(p["prompt"] for p in prompts)) == 2 * N
    return head, prompts, layers


def manifest(prompts):
    return {
        key: dict(section="train", rows=[p["train_row"] for p in group], prompts=[p["prompt"] for p in group])
        for key, group in (("F", prompts[:N]), ("T", prompts[N:]))
    }


def projection(out, prompts, number):
    """PC1 of the 40 normalized block states, computed independently by block."""
    assert json.loads((out / f"fig{number}-rows.json").read_text()) == manifest(prompts)
    with np.load(out / f"fig{number}-states.npz") as z:
        np.testing.assert_array_equal(z["layers"], list(D.DEPTHS))
        assert int(z["nF"]) == N and z["pc1"].shape == (len(D.DEPTHS), 2 * N)
        ys, shares = z["pc1"], z["var"][:, 0]
    # The sign of a principal component is arbitrary. Orient adjacent blocks
    # consistently by matching prompts, without using any labels or scores.
    ys = (ys - ys.mean(1, keepdims=True)) / ys.std(1, keepdims=True)
    for j in D.DEPTHS:
        if (ys[j] @ ys[j - 1] if j else ys[0, np.argmax(abs(ys[0]))]) < 0:
            ys[j] *= -1
    assert np.isfinite(ys).all()
    return ys, shares


def sweep(out, moments, number=8):
    cache = load_cache()
    if number == 9:
        screen(out, *cache, moments)
    head, prompts, layers = select(number, cache)
    ix = [p["train_row"] for p in prompts]
    ys, shares = projection(out, prompts, number)
    summary, points, xs, distances = [], [], [], []
    for j in D.DEPTHS:
        p = layers[j]
        sec = p["sections"]["train"]
        assert p["layer"] == j and np.all(sec["best_fact"][ix] == head)
        raw = sec["best_logit"][ix].astype(float)
        np.testing.assert_array_equal(raw.astype(np.float16), sec["logits"][ix, head])
        norm = float(p["w_norm"][head])
        assert norm > 0
        scores = (raw - p["threshold"]) / norm
        distances.append(scores.tolist())
        np.testing.assert_array_equal(scores >= 0, sec["active"][ix])
        f, r = scores[:N], scores[N:]
        mf, mr, sf, sr, g, b = moments(f, r)
        assert sf > 0 and sr > 0
        np.testing.assert_allclose([(mf - b) / sf, (b - mr) / sr], g)
        x = 2 * (scores - b) / (sf + sr)
        xs.append(x)
        summary.append(dict(block=j, mu_forget=mf, mu_retain=mr, sigma_forget=sf, sigma_retain=sr,
                            mean_gap=mf - mr, sigma_sum=sf + sr, gamma=g, fitted_b=b,
                            n_forget=N, n_retain=N, forget_edit_at_b=int((f >= b).sum()),
                            retain_bypass_at_b=int((r < b).sum()), forget_edit_deployed=int((f >= 0).sum()),
                            retain_bypass_deployed=int((r < 0).sum()), logit_cutoff=p["threshold"],
                            weight_norm=norm, pc1_fraction=shares[j]))
        for k, prompt in enumerate(prompts):
            points.append(dict(block=j, prompt_id=prompt["prompt_id"], label=prompt["label"], split=prompt["split"],
                               logit=raw[k], score=scores[k], x=x[k], pc1_z=ys[j, k],
                               route_at_b="edit" if x[k] >= 0 else "bypass",
                               deployed_route="edit" if scores[k] >= 0 else "bypass"))
    # A self-contained companion for tracing individual prompts through the sweep.
    payload = dict(prompts=prompts, layers=summary, x=np.array(xs).tolist(), y=ys.tolist(), scores=distances)
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    splits = Counter(p["split"] for p in prompts)
    labels = dict(NUMBER=str(number), TITLE=TITLES[number], QUESTION=QUESTIONS[number],
                  INTRO=INTRO[number], FIT=str(splits["fit"]), CAL=str(splits["calibration"]), AUDIT=str(splits["audit"]))
    for key, value in labels.items():
        template = template.replace(f"__{key}__", escape(value))
    (out / f"fig{number}.html").write_text(template.replace("__DATA__", data), encoding="utf-8")
    write_csv(out / f"fig{number}-prompts.csv", prompts)
    write_csv(out / f"fig{number}-layers.csv", summary)
    write_csv(out / f"fig{number}-scores.csv", points)
    return summary, np.array(xs), ys


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--figure", type=int, choices=FACTS, default=8)
    number = parser.parse_args().figure
    dest = D.OUT / "read_story"
    dest.mkdir(parents=True, exist_ok=True)
    selected = manifest(select(number)[1])
    (dest / f"fig{number}-rows.json").write_text(json.dumps(selected, indent=2) + "\n")
