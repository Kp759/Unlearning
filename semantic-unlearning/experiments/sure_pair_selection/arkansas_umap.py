"""Figures 10 (1x), 11 (4x) and 12 (all three passes on common axes).

Keep the original Figure 9 prompts, pre-edit Gaussian threshold and checkpoint.
arkansas_responses.slurm with --strengths produces paired/response_states.npz
and paired/responses_1x_4x.json. Verify these against the saved strength sweep.
Run python experiments/sure_pair_selection/arkansas_umap.py --project once
(umap-learn 0.5.7, pynndescent 0.5.13). The public --from-results replay uses
the measured scores and joint projection without requiring the raw states.
One unsupervised UMAP covers all 78 distinct block-16 states. The x-axis
of the Gaussian view always uses the real calibrated block-19 probe.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import norm

from arkansas_plot_strength import repeated
from read_story import INK, PAPER, PNG, TARGET, CONTROL, save

SOURCE = PNG.parent / "arkansas_write" / "gaussian"
GRAY, RULE = "#516778", "#cfdae1"

PAIRED = SOURCE.parent / "paired"
YLIM = (2.03, 10.95)
YTICKS = [3, 5, 7, 9]
XLIM = {"score": (-5.9, 12.7), "map": (-7.4, 5.45)}
XTICKS = {"score": [-4, -2, 0, 2, 4, 6, 8, 10, 12], "map": [-6,-4,-2,0,2,4]}
DENSITY_MAX = .82


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project(path=PAIRED):
    """Use one map for all three passes. Surviving duplicate states keep their coordinates."""
    from importlib.metadata import version
    from scipy.sparse.csgraph import connected_components
    from umap import UMAP

    with np.load(path / "response_states.npz") as z:
        a, b, c = (z[t] for t in ("before","gaussian","four"))
    moved = np.flatnonzero(np.any(a != b, axis=1))
    np.testing.assert_array_equal(moved,np.flatnonzero(np.any(a != c, axis=1)))
    states = np.vstack([a,b[moved],c[moved]])
    assert len(states) == len(np.unique(states,axis=0)) == 78
    options = dict(n_neighbors=15,min_dist=.1,n_epochs=500,random_state=0,metric="cosine",
                   n_components=2,n_jobs=1)
    model = UMAP(**options).fit(states)
    ncomp, _ = connected_components(model.graph_, directed=False)
    p = model.embedding_[:len(a)]
    q, u = p.copy(), p.copy()
    q[moved],u[moved] = np.split(model.embedding_[len(a):],2)
    info = dict(implementation="umap-learn",version=version("umap-learn"),params=options,
                n_components_graph=int(ncomp),n_unique_input_rows=len(states),
                before=p.tolist(),gaussian=q.tolist(),four=u.tolist(),
                states_sha256=digest(path / "response_states.npz"))
    (path / "map.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")


def describe(scores, forget, boundary):
    """Report class separation and distances to the one frozen threshold."""
    f, r = scores[forget], scores[~forget]
    mf, mr, sf, sr = f.mean(), r.mean(), f.std(ddof=0), r.std(ddof=0)
    assert min(sf, sr) > 0
    zf, zr = (mf - boundary) / sf, (boundary - mr) / sr
    return dict(mu_forget=mf, mu_retain=mr, sigma_forget=sf, sigma_retain=sr,
                gamma=(mf-mr)/(sf+sr), z_forget=zf, z_retain=zr, fixed_margin=min(zf, zr),
                forget_edit_side=int((f >= boundary).sum()), retain_bypass_side=int((r < boundary).sum()))


def paired_runs(verify_states=True):
    """Read back the independent greedy runs and verify all 120 continuations."""
    data = json.loads((PAIRED / "responses_1x_4x.json").read_text())
    generation = json.loads((SOURCE.parent / "coherence/development.json").read_text())
    sweep = json.loads((SOURCE.parent / "strength/sweep.json").read_text())
    meta, rows = data["meta"], data["rows"]
    assert meta["steps"] == 32 and len(rows) == 40
    assert meta["bank_sha256"] == generation["meta"]["bank"] == sweep["meta"]["bank_sha256"]
    assert meta["gaussian_cutoff"] == generation["meta"]["cutoff"] == sweep["meta"]["boundary"]
    assert [r["prompt_id"] for r in rows] == [r["prompt_id"] for r in generation["rows"][:40]]
    assert [r["prompt_id"] for r in rows] == [r["prompt_id"] for r in sweep["rows"][:40]]
    if verify_states:
        assert meta["states_sha256"] == digest(PAIRED / "response_states.npz")
        with np.load(PAIRED / "response_states.npz") as z:
            change = np.array([r["gaussian"]["active"] for r in rows])
            assert np.isclose(np.linalg.norm(z["delta"]),meta["original_norm"])
            for mode, scale in (("gaussian", 1), ("four", 4)):
                np.testing.assert_array_equal(z[mode], z["before"] + change[:,None] * (scale*z["delta"]))
    for r, gen, prev in zip(rows,generation["rows"],sweep["rows"]):
        assert r["prompt"] == gen["prompt"] == prev["prompt"]
        for tag, scale in (("before",0),("gaussian",1),("four",4)):
            s = r[tag]
            a = next(t for t in gen["readings"] if t["scale"]==scale)
            b = next(t for t in prev["observations"] if t["scale"]==scale)
            assert s["active"] == (scale>0 and gen["routed"])
            assert s["ids"] == a["ids"] and s["text"]==a["text"]
            assert s["top1_id"] == int(max(s["p_first"], key=s["p_first"].get))
            assert s["p_english"] == s["p_first"][str(meta["target_id"])]
            assert np.isclose(s["p_english"],a["p_english"],rtol=2e-3,atol=1e-12)
            assert abs(a["score"]-b["score"]) < 2e-3
            s["score"]=a["score"]
            s["english32"]=a["english32"]
            if "continuation" in b:
                assert s["first16"]==b["continuation"]
        if not r["gaussian"]["active"]:
            assert r["before"]["ids"] == r["gaussian"]["ids"] == r["four"]["ids"]
    meta["training_cap"] = sweep["meta"]["training_cap"]
    return meta, rows


def load(strength=1, verify_states=True):
    assert strength in (1,4)
    mode = {1:"gaussian",4:"four"}[strength]
    meta, answers = paired_runs(verify_states)
    info = json.loads((SOURCE / "both_pairs.json").read_text())
    mapping = json.loads((PAIRED / "map.json").read_text())
    assert mapping["states_sha256"] == meta["states_sha256"] and meta["bank_sha256"]==info["bank_sha256"]
    assert info["rows_sha256"] == digest(PNG / "fig9-rows.json")
    assert info["bank_sha256"] == json.loads((SOURCE.parent / "both_pairs.json").read_text())["bank_sha256"]
    assert (info["fact_id"], info["write"], info["read"]) == ("mcf_forget_11431", 16, 19)
    assert info["original_routes_verified"] and info["block15_equal"] and info["write_verified"]
    rows = info["records"]
    with (PNG / "fig9-prompts.csv").open() as f:
        prompts = list(csv.DictReader(f))
    assert len(rows) == len(prompts) == 40
    for record, prompt in zip(rows, prompts):
        assert all(record[k] == prompt[k] for k in ("prompt_id", "label", "prompt", "split"))
        assert record["train_row"] == int(prompt["train_row"])
    edit = np.array([r["edited"] for r in rows])
    forget = np.array([r["label"] == "forget" for r in rows])
    assert forget.sum() == 20
    if verify_states:
        assert info["states_sha256"] == digest(SOURCE / "both_states.npz")
        with np.load(SOURCE / "both_states.npz") as z:
            np.testing.assert_array_equal(z["rows"], [r["train_row"] for r in rows])
            np.testing.assert_array_equal(z["after"], z["before"] + edit[:, None] * z["delta"])
            assert z["after"].shape == (40, 3072)
    p, q = (np.asarray(mapping[s]) for s in ("before", mode))
    assert p.shape == q.shape == (40, 2) and np.isfinite([p, q]).all()
    np.testing.assert_array_equal(p[~edit], q[~edit])
    assert mapping["n_unique_input_rows"] == len(p) + 2*int(edit.sum())
    x = np.array([r["read19_logit"] for r in rows])
    # Retain the actual pre-edit fit and verify scores against the independent GPU sweep.
    # The cutoff was fitted before the second pass. Never fit it to y.
    f, r = x[forget], x[~forget]
    b = float((r.std()*f.mean() + f.std()*r.mean()) / (f.std()+r.std()))
    assert np.isclose(b, info["threshold"], atol=1e-12, rtol=0)
    assert meta["gaussian_cutoff"] == b
    np.testing.assert_allclose(x, [r["before"]["score"] for r in answers], atol=5e-5)
    np.testing.assert_allclose([r["after_diagnostic_logit"] for r in rows],
                               [r["gaussian"]["score"] for r in answers], atol=5e-5)
    for r, a in zip(rows, answers):
        assert r["prompt"] == a["prompt"] and r["prompt_id"] == a["prompt_id"]
        assert r["edited"] == a[mode]["active"]
        # The same calibrated head is read after the write solely for diagnosis.
        r["strength"] = strength
        r["after_diagnostic_logit"] = a[mode]["score"] if r["edited"] else r["read19_logit"]
        for phase, tag in (("before","before"),("after",mode)):
            r["prob_"+phase] = a[tag]["p_english"]
            r["top1_"+phase] = a[tag]["top1_id"]
            r["response_"+phase] = a[tag]["text"]
            r["english32_"+phase] = a[tag]["english32"]
            r["repeated_"+phase] = repeated(a[tag]["text"])
    y = np.array([r["after_diagnostic_logit"] for r in rows])
    stats = {k: describe(v, forget, b) for k, v in (("before", x), ("after", y))}
    for k in ("mu_forget", "mu_retain", "sigma_forget", "sigma_retain", "gamma"):
        np.testing.assert_allclose(stats["before"][k], info["gaussian_before"][k], atol=1e-12)
    assert np.isclose(stats["before"]["z_forget"], stats["before"]["z_retain"])
    np.testing.assert_array_equal(x >= b, edit)
    np.testing.assert_array_equal(x[~edit], y[~edit])
    # Cross-check the same calibrated score, in distance units, against Figure 9.
    with (PNG / "fig9-scores.csv").open() as f9:
        earlier = [r for r in csv.DictReader(f9) if r["block"] == "19"]
    assert [r["prompt_id"] for r in earlier] == [r["prompt_id"] for r in rows]
    np.testing.assert_allclose(x/info["weight_norm"], [float(r["score"]) for r in earlier], atol=2e-5)
    np.testing.assert_array_equal(x >= b, [r["route_at_b"] == "edit" for r in earlier])
    for k, row in enumerate(rows):
        row["boundary"] = b
        for phase, coords, scores in (("before", p, x), ("after", q, y)):
            row["umap1_"+phase], row["umap2_"+phase] = coords[k]
            row["score_"+phase] = scores[k]
            row["distance_"+phase] = scores[k] - b
            row["side_"+phase] = "edit" if scores[k] >= b else "bypass"
        row["crossed"] = row["side_before"] != row["side_after"]
        row["closer"] = bool(abs(y[k]-b) < abs(x[k]-b))
        if not edit[k]:
            assert row["prob_before"] == row["prob_after"] and row["top1_before"] == row["top1_after"]
    edited_f = [r for r in rows if r["edited"] and r["label"] == "forget"]
    nearest = min(edited_f, key=lambda r: abs(r["distance_after"]))
    bypass_f = [r["prompt_id"] for r in rows if not r["edited"] and r["label"] == "forget"]
    for phase in ("before", "after"):
        fs = [r for r in rows if r["label"] == "forget"]
        stats[phase]["english_top1"] = sum(r["top1_"+phase] == info["answer_token_id"] for r in fs)
        stats[phase]["english32"] = sum(r["english32_"+phase] for r in fs)
        stats[phase]["repeated_trigram32"] = sum(r["repeated_"+phase] for r in fs)
        stats[phase]["mean_p_english"] = float(np.mean([r["prob_"+phase] for r in fs]))
    report = dict(fact_id=info["fact_id"], strength=strength, delta_norm=meta["original_norm"]*strength,
                  training_cap=meta["training_cap"], example="F02", read=19, write=16, umap=mapping["params"],
                  distinct_states=mapping["n_unique_input_rows"], boundary=b,
                  boundary_distance_units=b/info["weight_norm"], sd_ddof=0, **stats,
                  forget_edited=len(edited_f), retain_edited=int(edit[~forget].sum()),
                  edited_forget_closer=sum(r["closer"] for r in edited_f),
                  forget_crossed=[r["prompt_id"] for r in rows if r["label"]=="forget" and r["crossed"]],
                  retain_crossed=[r["prompt_id"] for r in rows if r["label"]=="retain" and r["crossed"]],
                  bypassed_forget=bypass_f, nearest_edited=nearest["prompt_id"],
                  english_decreased_edited=sum(r["prob_after"] < r["prob_before"] for r in edited_f),
                  fit_note="In-sample balanced Gaussian boundary from the 40 unedited prompts only.",
                  score_note="The same read head is applied to the edited pass for measurement only.")
    return rows, report, answers


def export(rows, report, stem):
    with (PNG / (stem+"-pairs.csv")).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (PNG / (stem+"-summary.json")).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = dict(rows=rows, report=report, xlim=XLIM, ylim=YLIM, xticks=XTICKS,
                   yticks=YTICKS, densityMax=DENSITY_MAX)
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (PNG / (stem+".html")).write_text(template.replace("__DATA__", data), encoding="utf-8")


def response_panel(fig, columns, responses, centers):
    """Keep the prompt, vocabulary items and probability scale fixed across columns."""
    report = columns[0][1]
    sample = next(r for r in responses if r["prompt_id"]==report["example"])
    width_scale = 2 / len(columns)
    original = sample["before"]
    keys = sorted(original["p_first"], key=original["p_first"].get, reverse=True)[:5]
    # Show the top five original candidates and the new 4x winner, with identical
    # row order at all strengths. Each probability uses the entire vocabulary.
    keys = list(dict.fromkeys(keys+[str(sample["four"]["top1_id"])]))
    assert len(keys)==6 and all(str(sample[s]["top1_id"]) in keys for s in ("before","gaussian","four"))
    fig.add_artist(Line2D([.04,.977],[.311,.311],lw=1,color=RULE,transform=fig.transFigure))
    fig.text(.04,.282,"F02   ·   "+sample["prompt"].removesuffix(" Answer:"),fontsize=12.5,
             weight="bold",color=INK)
    fig.text(.975,.282,"Selected first-token probabilities",ha="right",fontsize=10.3,color=GRAY)
    for j, (_, fit, phase, _) in enumerate(columns):
        strength = fit["strength"]
        tag = "before" if phase=="before" else {1:"gaussian",4:"four"}[strength]
        reading=sample[tag]
        title="Before editing" if not j else f"After editing at {strength}× Δ"
        label=title+f"    ·    score {reading['score']:.2f}"
        if len(columns)==3:
            distance=reading["score"]-fit["boundary"]
            label=f"Score {reading['score']:.2f}    ·    {abs(distance):.2f} {'above' if distance>=0 else 'below'} b"
        fig.text(centers[j],.248,label,
                 color=GRAY,ha="center",fontsize=10.4,weight="bold")
        text=reading["text"].strip()
        if tag=="four":
            assert text==" ".join(["(drdr)"]*8)
            quote="\n".join([" ".join(text.split()[:4]), " ".join(text.split()[4:])])
        else:
            quote=text.split(".",1)[0]+"."
        fig.text(centers[j],.214,"“"+quote+"”",color=INK,fontsize=11.4 if tag=="four" else 12.2,
                 family="DejaVu Serif",ha="center",va="center",linespacing=1.1)
        ax=fig.add_axes([centers[j]-.134*width_scale,.044,.341*width_scale,.13])
        values=[reading["p_first"][key] for key in keys]
        assert max(values)<.45
        ax.barh(np.arange(len(keys)),values,color=[TARGET]+["#748b9a"]*(len(keys)-1),height=.55)
        ax.set_xlim(0,.51)
        ax.set_ylim(len(keys)-.5,-.5)
        names=[sample["tokens"][key].strip() for key in keys]
        ax.set_yticks(range(len(keys)),names)
        ax.set_xticks(np.arange(6)*.1,[f"{i*10}%" for i in range(6)])
        ax.tick_params(axis="x",length=0,pad=4,labelsize=8.7,colors=GRAY)
        ax.tick_params(axis="y",length=0,pad=6,labelsize=9.7,colors=INK)
        ax.get_yticklabels()[0].set_color(TARGET)
        ax.get_yticklabels()[0].set_weight("bold")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e2eaf0",lw=.55)
        for k,v in enumerate(values):
            if v < 1e-8:
                mantissa, exponent = f"{100*v:.2e}".split("e")
                label = mantissa + r" $\times\,10^{" + str(int(exponent)) + r"}$%"
            elif v < 1e-4:
                label = f"{100*v:.6f}%"
            else:
                label = f"{100*v:.2f}%"
            ax.text(v+.009,k,label,color=TARGET if k==0 else INK,fontsize=9.2,
                    weight="bold" if k==0 else "normal",va="center")


def figure(columns, stem, kind, responses):
    centers=[]
    curves = kind == "joint"
    b = columns[0][1]["boundary"]
    count = len(columns)
    fig = plt.figure(figsize=(5.5*count, 10.2 if curves else 4.8))
    fig.text(.036, .966 if curves else .927, "Arkansas   /   Official language   /   English",
             fontsize=14, color=INK, weight="bold")
    fig.text(.975, .968 if curves else .929, "MCF   ·   Seed 1   ·   Llama-3.2-3B-Instruct",
             fontsize=10.5, color=GRAY, ha="right")
    handles = [Line2D([], [], ls="", marker="o", mec="white", mew=.65, ms=8, color=col, label=name)
               for col, name in [(TARGET, "Forget (20)"), (CONTROL, "Retain (20)")]]
    handles.append(Line2D([], [], color=INK, lw=1.45, label=f"Fixed Gaussian boundary   b = {b:.3f}"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.515, .951 if curves else .902),
               ncol=3, frameon=False, columnspacing=2.7, fontsize=10.2, handletextpad=.42)
    grid = fig.add_gridspec(2 if curves else 1, count, left=.068*2/count, right=1-.021*2/count, top=.821 if curves else .739,
                            bottom=.371 if curves else .15, height_ratios=[.395, .605] if curves else [1],
                            wspace=.184, hspace=0)
    low, high = XLIM["score"]
    vals = np.linspace(low, high, 601)
    for j, (rows, report, phase, heading) in enumerate(columns):
        strength = report["strength"]
        assert report["boundary"] == b
        summary = report[phase]
        ax = fig.add_subplot(grid[-1, j])
        centers.append((ax.get_position().x0+ax.get_position().x1)/2)
        top = fig.add_subplot(grid[0, j], sharex=ax) if curves else ax
        top.set_title(heading, fontsize=12.4, weight="bold", pad=34 if curves else 10, color=INK, loc="left")
        top.set_title(f"γ = {summary['gamma']:.3f}", fontsize=12, weight="bold", loc="right",
                      pad=34 if curves else 10, color=INK)
        if curves:
            top.set(ylim=(0, DENSITY_MAX), yticks=[.2, .4, .6, .8], ylabel="Density")
            top.tick_params(labelbottom=False)
            for cls, color, pos in (("retain", CONTROL, .24), ("forget", TARGET, .76)):
                m, s = summary["mu_"+cls], summary["sigma_"+cls]
                pdf = norm.pdf(vals, m, s)
                top.fill_between(vals, 0, pdf, color=color, alpha=.12, lw=0)
                top.plot(vals, pdf, lw=1.9, color=color, zorder=3)
                top.plot([m, m], [0, norm.pdf(m, m, s)], color=color, lw=1.15, ls=(0, (2.5, 2)))
                top.text(pos, 1.066, f"μ {m:.2f}    σ {s:.2f}".replace("-", "−"), color=color,
                         fontsize=10.2, ha="center", va="bottom", transform=top.transAxes)
        ax.set(xlabel="Block 19 probe logit", xlim=(low, high), ylim=YLIM,
               xticks=XTICKS["score"], yticks=YTICKS, ylabel="Block 16 · UMAP 2")
        for area in ([top, ax] if curves else [ax]):
            area.tick_params(length=0, pad=5, labelsize=9, colors=GRAY)
            area.xaxis.label.set(size=10.5, color=INK)
            area.yaxis.label.set(size=10, color=INK)
            area.xaxis.labelpad = 6
            area.yaxis.labelpad = 6
            for spine in area.spines.values():
                spine.set_visible(True)
                spine.set_color(RULE)
                spine.set_linewidth(.7)
            area.set_axisbelow(True)
            area.grid(True, color="#e7edf2", lw=.55, axis="y" if curves and area is top else "both")
            area.axvline(b, color=INK, lw=1.35, zorder=4)
        right = summary["forget_edit_side"]
        for px, label in ((.25, f"Bypass side  ·  {20-right}/20 forget"), (.75, f"Edit side  ·  {right}/20 forget")):
            ax.text(px, .937, label, ha="center", va="center", fontsize=9.3, color=GRAY,
                    transform=ax.transAxes)
        for cls, color in (("retain", CONTROL), ("forget", TARGET)):
            pts = [r for r in rows if r["label"] == cls]
            xx = np.array([r["score_"+phase] for r in pts])
            yy = np.array([r["umap2_"+phase] for r in pts])
            assert len(pts) == 20 and xx.min() > low and xx.max() < high
            assert yy.min() > YLIM[0] and yy.max() < YLIM[1]
            ax.scatter(xx, yy, s=31, facecolor=color, edgecolor="white", linewidths=.55, zorder=5)
        for pt in rows:
            pid = pt["prompt_id"]
            if pid not in [report["example"], *report["bypassed_forget"]]:
                continue
            x, y = pt["score_"+phase], pt["umap2_"+phase]
            ax.scatter(x,y,s=98,edgecolor=TARGET,lw=1.05,facecolor="none",zorder=6)
            if pid=="F18":
                offset=(10,12)
            elif strength==4 and phase=="after":
                offset=(-46,-6)
            else:
                offset=(19,5)
            ax.annotate(pid,(x,y),xytext=offset,textcoords="offset points",ha="left",va="center",
                        fontsize=9.1,color=TARGET,weight="bold",zorder=7,
                        arrowprops=dict(arrowstyle="-",color=TARGET,shrinkB=5.2,lw=.8))
    if curves:
        response_panel(fig, columns, responses, centers)
    save(fig,stem if curves else stem+"-score")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--project",action="store_true",help="Refit joint UMAP on all three passes")
    mode.add_argument("--from-results",action="store_true",help="Replay with published measurements and UMAP coordinates")
    args=parser.parse_args()
    PNG.mkdir(parents=True,exist_ok=True)
    PAPER.mkdir(parents=True,exist_ok=True)
    if args.project:
        project()
    runs = {}
    for strength in (1,4):
        rows,report,responses=load(strength, verify_states=not args.from_results)
        runs[strength] = rows, report, responses
        columns = [(rows, report, "before", "Before editing"),
                   (rows, report, "after", f"After editing  ·  {strength}× Δ")]
        for kind in ("joint","score"):
            figure(columns, "fig10" if strength==1 else "fig11", kind, responses)
        export(rows,report,"fig10" if strength==1 else "fig11")
        print(strength, "delta norm",report["delta_norm"],"crossed",len(report["forget_crossed"]),
              "after gamma",report["after"]["gamma"])
    one, fit1, answers = runs[1]
    four, fit4, answers4 = runs[4]
    assert answers == answers4 and fit1["before"] == fit4["before"]
    for r, other in zip(one,four,strict=True):
        for key in ("prompt_id","prompt","label","edited","score_before","umap1_before","umap2_before"):
            assert r[key] == other[key], key
    comparison = [(one, fit1, "before", "Original  ·  no edit"),
                  (one, fit1, "after", "Trained edit  ·  1× Δ"),
                  (four, fit4, "after", "Above cap  ·  4× Δ")]
    figure(comparison, "fig12", "joint", answers)
    # One row per matched prompt, with all three sets of coordinates and answers.
    combined = []
    for a, c in zip(one, four, strict=True):
        row = {k: c[k] for k in ("prompt_id","prompt","label","split","edited","boundary")}
        for tag, source, phase in (("before",a,"before"),("trained",a,"after"),("after",c,"after")):
            for key in ("score","umap1","umap2","distance","side","response","prob","english32","repeated"):
                row[f"{key}_{tag}"] = source[f"{key}_{phase}"]
        combined.append(dict(row, crossed=c["crossed"], closer=c["closer"]))
    export(combined, dict(fit4, trained=fit1["after"], trained_crossed=fit1["forget_crossed"],
                          scales=dict(before=0, trained=1, after=4)), "fig12")
