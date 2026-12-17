"""Verify and export the isolated Arkansas inference sweep. No model changes."""
import csv
import json
from pathlib import Path
import re
from statistics import mean

root = Path("output/sure_pair_selection/arkansas_write")
out = root / "strength"


def emit(name, data):
    with (out / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def check(data):
    ref = json.loads((root/"gaussian"/"both_pairs.json").read_text())
    meta, rows = data["meta"], data["rows"]
    assert len(rows) == len(set(r["prompt"] for r in rows)) == 52
    assert ref["bank_sha256"] == meta["bank_sha256"]
    assert ref["threshold"] == meta["boundary"]
    assert meta["decode_tokens"] == 16
    assert meta["at_cap"] in meta["scales"]
    flat, generation = [], []
    for i,r in enumerate(rows):
        assert [t["scale"] for t in r["observations"]] == meta["scales"]
        at = {v["scale"]:v for v in r["observations"]}
        if r["group"] in ("mcf", "new") or (meta["device"] == "cuda" and r["group"] == "forget"):
            required = (0., 1., meta["at_cap"], 4.) if meta["device"] == "cuda" else (0., 1.)
            assert all("continuation" in at[a] for a in required), "Waiting for all decoding steps"
        assert r["routed"] == (at[0]["score"] >= meta["boundary"])
        if i < 40:
            src = ref["records"][i]
            assert r["prompt"] == src["prompt"] and r["prompt_id"] == src["prompt_id"]
            assert src["edited"] == r["routed"]
            assert abs(src["read19_logit"] - at[0]["score"]) < .001
            assert abs(src["after_diagnostic_logit"] - at[1]["score"]) < .001
        for a,val in at.items():
            assert val["crossed"] == ((val["score"] >= meta["boundary"]) != r["routed"])
            if not r["routed"]:
                assert val["score"] == at[0]["score"] and val["p_english"] == at[0]["p_english"]
            if "continuation" in val:
                assert bool(re.search(r"\benglish\b", val["continuation"], re.I)) == val["english_word"]
                if not r["routed"]:
                    assert val["continuation"] == at[0]["continuation"]
            flat.append(dict(id=r["prompt_id"], group=r["group"], route=r["routed"],
                             cutoff=meta["boundary"], scale=a, norm=a*meta["delta_norm"] if r["routed"] else 0,
                             score=val["score"], crossed=val["crossed"], p_english=val["p_english"],
                             top_english=val["top1_id"]==ref["answer_token_id"], other_tv=val["tv_other"]))
        if "continuation" in at[0]:
            entry = dict(id=r["prompt_id"], group=r["group"], prompt=r["prompt"],
                         routed=r["routed"], pre_edit_score=at[0]["score"])
            for a,v in at.items():
                if "continuation" in v:
                    tag = "cap" if a==meta["at_cap"] else f"{a:g}x"
                    entry[tag+"_continuation"] = v["continuation"]
                    entry[tag+"_english_mentioned"] = v["english_word"]
            generation.append(entry)
    emit("scores.csv", flat)
    emit("continuations.csv", generation)
    return rows

def summarize(rows, meta):
    summaries = []
    for k,s in enumerate(meta["scales"]):
        for group in ("forget","retain","mcf","new"):
            sample = [r for r in rows if r["group"] == group]
            obs = [r["observations"][k] for r in sample]
            treated = [r["observations"][k] for r in sample if r["routed"]]
            coded = [x for x in obs if "continuation" in x]
            summaries.append(dict(group=group, scale=s, norm=s*meta["delta_norm"], n=len(sample),
                                  routed=len(treated), b=meta["boundary"], crossed=sum(x["crossed"] for x in obs),
                                  mean_score=mean(x["score"] for x in obs),
                                  mean_p_english=mean(x["p_english"] for x in obs),
                                  top_english=sum(x["top1_id"]==6498 for x in obs),
                                  mean_tv_other_routed=mean(x["tv_other"] for x in treated) if treated else None,
                                  generated_n=len(coded),
                                  english_mentioned=sum(x["english_word"] for x in coded) if coded else None))
    emit("summary.csv",summaries)



def chart(data):
    """Fix height to the original UMAP 2 to follow the same IDs across strengths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    meta, rows = data["meta"], data["rows"][:40]
    assert meta["device"] == "cuda"
    with (root.parent/"read_story"/"fig10-pairs.csv").open() as f:
        pairs = list(csv.DictReader(f))
    assert [r["prompt_id"] for r in rows] == [p["prompt_id"] for p in pairs]
    height = [float(p["umap2_before"]) for p in pairs]
    ink, muted, red, blue = "#172d40", "#4d6377", "#cc3036", "#1769b0"
    fig, axes = plt.subplots(1,4,figsize=(14,6.2),sharey=True)
    fig.subplots_adjust(left=.056, right=.985, bottom=.285, top=.725, wspace=.09)
    fig.text(.035,.925,"Arkansas   /   Official language   /   English",color=ink,fontsize=16,weight="bold")
    fig.text(.982,.928,"Llama-3.2-3B-Instruct    ·    MCF    ·    Seed 1",color=muted,ha="right",fontsize=11.5)
    keys = [Line2D([],[],ls="",marker="o",ms=7,color=c,label=n)
            for c,n in ((red,"Forget (20)"),(blue,"Retain (20)"))]
    keys.append(Line2D([],[],lw=1.5,color=ink,label=f"Fixed Gaussian boundary   b = {meta['boundary']:.3f}"))
    fig.legend(handles=keys,loc="upper center",bbox_to_anchor=(.5,.893),ncol=3,
               fontsize=11,frameon=False,columnspacing=3,handletextpad=.6,labelcolor=ink)
    scales = [0., 1., meta["at_cap"], 4.]
    headings = ["No edit  ·  0×", "Trained vector  ·  1×", "At training cap  ·  2.53×", "Above cap  ·  4×"]
    for ax,s,heading in zip(axes,scales,headings):
        idx = meta["scales"].index(s)
        observations = [r["observations"][idx] for r in rows]
        ax.set_title(heading,fontsize=12.6,weight="bold",color=ink,pad=12)
        ax.set(xlim=(-3.95,10.3),ylim=(6.18,14.88),xticks=[-2,0,2,4,6,8,10],yticks=[7,9,11,13])
        ax.tick_params(length=0,labelsize=9.5,pad=6,colors=muted)
        for spine in ax.spines.values():
            spine.set_color("#d3dfe8")
        ax.set_axisbelow(True)
        ax.grid(color="#e4ebf1",lw=.6)
        ax.axvline(meta["boundary"],color=ink,lw=1.3)
        for x, side in ((.255,"Bypass"),(.755,"Edit")):
            ax.text(x,.936,side,fontsize=10.2,ha="center",color=muted,transform=ax.transAxes)
        for sl,c in [(slice(20,40),blue),(slice(0,20),red)]:
            ax.scatter([t["score"] for t in observations[sl]],height[sl],
                       color=c,edgecolor="white",linewidths=.55,s=35,zorder=4)
        count = sum(t["crossed"] for t in observations[:20])
        hits = sum(t["english_word"] for t in observations[:20])
        ax.text(.5,-.22,f"{count} of 19 crossed",weight="bold",ha="center",color=ink,
                transform=ax.transAxes,fontsize=11.5)
        ax.text(.5,-.335,f"“English” in {hits} of 20 outputs",ha="center",color=ink,
                transform=ax.transAxes,fontsize=10.6)
    axes[0].set_ylabel("Pre-edit UMAP 2 (held fixed)",fontsize=10.6,color=ink,labelpad=10)
    fig.text(.52,.046,"Horizontal position shows the block-19 score. F18 started below the cutoff. "
             "Counts cover the first 16 greedy tokens of each forget prompt.",ha="center",color=muted,fontsize=10.6)
    fig.savefig(out/"strength.png",dpi=180)
    fig.savefig(out/"strength.svg",metadata={"Date":None})
    plt.close(fig)


if __name__ == "__main__":
    data = json.loads((out/"sweep.json").read_text())
    summarize(check(data),data["meta"])
    if data["meta"]["device"] == "cuda":
        chart(data)
