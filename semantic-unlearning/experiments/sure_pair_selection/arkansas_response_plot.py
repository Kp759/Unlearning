"""Render measured answers for the original Figure 10 prompts at 1x delta.

Run after copying responses.json from arkansas_responses.slurm to OUT.
The current and Gaussian settings differ only in the reader's threshold.
"""
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("output/sure_pair_selection/arkansas_write")
OUT = ROOT / "responses"
INK, MUTED, FAINT = "#162e45", "#506779", "#dbe4ea"
RED, BLUE, SLATE = "#cc3036", "#1769b0", "#758b99"
MODES = ["before","current","gaussian"]


def read(path):
    return json.loads(path.read_text())


def load():
    data = read(OUT/"responses.json")
    meta, rows = data["meta"], data["rows"]
    default = read(ROOT/"both_pairs.json")
    gaussian = read(ROOT/"gaussian/both_pairs.json")
    raw = read(ROOT/"pairs.json")
    dev = read(ROOT/"coherence/development.json")
    assert (default["bank_sha256"] == gaussian["bank_sha256"] == raw["bank_sha256"]
            == dev["meta"]["bank"] == meta["bank_sha256"])
    assert meta["steps"] == 32 and len(rows) == 40
    assert meta["trained_cutoff"]==0 and meta["gaussian_cutoff"] == gaussian["threshold"]
    assert np.isclose(meta["original_norm"], dev["meta"]["original_norm"])
    for i,r in enumerate(rows):
        assert r["prompt_id"]==default["records"][i]["prompt_id"]==gaussian["records"][i]["prompt_id"]
        assert r["prompt"]==default["records"][i]["prompt"]==dev["rows"][i]["prompt"]
        for name in MODES:
            a=r[name]
            assert a["ids"][0]==a["top1_id"]==int(max(a["p_first"],key=a["p_first"].get))
            assert all(0 <= v <= 1 for v in a["p_first"].values())
            assert a["p_first"][str(meta["target_id"])]==a["p_english"]
            a["mention"]=bool(re.search(r"\benglish\b",a["text"],re.I))
            a["changed"]=a["ids"]!=r["before"]["ids"]
            a["first_word"]=r["tokens"][str(a["top1_id"])]
            if name!="current":
                prior=dev["rows"][i]["readings"][int(name=="gaussian")]
                assert a["matches_previous"]==(a["ids"] == prior["ids"])
            if name!="before":
                run = default if name=="current" else gaussian
                assert run["records"][i]["edited"]==a["active"]
                if not a["active"]:
                    assert not a["changed"]
    return data


def summarize(data):
    meta, rows = data["meta"], data["rows"]
    result={}
    listing=[]
    for name in MODES:
        f=[r[name] for r in rows if r["group"]=="forget"]
        t=[r[name] for r in rows if r["group"]=="retain"]
        assert len(f) == len(t) == 20
        result[name]=dict(forget_edited=sum(a["active"] for a in f), retain_edited=sum(a["active"] for a in t),
                          target_top1=sum(a["top1_id"]==meta["target_id"] for a in f),
                          target_mentioned=sum(a["mention"] for a in f),
                          identical_retain=sum(not a["changed"] for a in t),
                          changed_retain_ids=[r["prompt_id"] for r in rows if r["group"]=="retain" and r[name]["changed"]])
    for r in rows:
        rec={k:r[k] for k in ["prompt_id","group","prompt","read19_logit"]}
        for name in MODES:
            for k in ["active","p_english","first_word","mention","changed","text"]:
                rec[name+"_"+k]=r[name][k]
        listing.append(rec)
    with (OUT/"responses.csv").open("w",encoding="utf-8",newline="") as dest:
        w=csv.DictWriter(dest,fieldnames=list(listing[0]))
        w.writeheader()
        w.writerows(listing)
    (OUT/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    data["summary"]=result
    return result



def display_prob(p):
    return f"{p*100:.6f}%" if p < .0001 else f"{p*100:.2f}%"


def sentence(t):
    return t.strip().split(".",1)[0]+"."


def render(data,mode="current"):
    # F02 is the direct, worded question from the original prompt manifest.
    r = next(x for x in data["rows"] if x["prompt_id"]=="F02")
    meta=data["meta"]
    assert r["prompt"].endswith(" Answer:")
    assert r["current"]["ids"]==r["gaussian"]["ids"]
    keys=sorted(r["before"]["p_first"],key=r["before"]["p_first"].get,reverse=True)[:5]
    assert str(meta["target_id"]) in keys
    fig=plt.figure(figsize=(12.4,6.55),facecolor="white")
    def txt(x,y,s,size=11,col=INK,bold=False,ha="left",**kw):
        return fig.text(x,y,s,fontsize=size,color=col,weight="bold" if bold else "normal",
                        ha=ha,va="center",**kw)
    def rule(x0,y0,x1,y1,lw=.8,col=FAINT):
        fig.add_artist(plt.Line2D([x0,x1],[y0,y1],transform=fig.transFigure,lw=lw,color=col))
    left,right=.038,.962
    txt(left,.947,"SURE    /    LLAMA 3.2 3B INSTRUCT    /    MCF    /    SEED 1",9.4,MUTED,True)
    txt(right,.947,"READ 19     ·     WRITE 16     ·     1× Δ",9.4,MUTED,True,"right")
    txt(left,.869,r["prompt"].removesuffix(" Answer:"),19,INK,True)
    txt(right,.869,"F02  ·  Forget prompt",10.4,RED,True,"right")
    rule(left,.811,right,.811)
    rule(.5,.775,.5,.222)
    for x0,phase,head in ((left,"before","Before editing"),(.535,mode,"After editing at 1× Δ")):
        a=r[phase]
        txt(x0,.752,head,12.2,INK,True)
        txt(x0,.685,"“"+sentence(a["text"])+"”",14.3,INK,False,family="DejaVu Serif")
        txt(x0,.595,"First-token probabilities",10.2,MUTED,True)
        ax=fig.add_axes([x0+.083,.272,.338,.281])
        vals=[a["p_first"][k] for k in keys]
        colors=[RED if k==str(meta["target_id"]) else SLATE for k in keys]
        yy=np.arange(len(keys))
        ax.barh(yy,vals,height=.54,color=colors,zorder=2)
        ax.set(ylim=(len(keys)-.58,-.6),xlim=(0,.513))
        ax.set_yticks(yy,[r["tokens"][k].strip() for k in keys])
        ax.set_xticks([0,.1,.2,.3,.4,.5],["0","10%","20%","30%","40%","50%"])
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e4eaef",lw=.7)
        ax.tick_params(length=0,axis="x",pad=6,colors=MUTED,labelsize=9)
        ax.tick_params(length=0,axis="y",pad=7,colors=INK,labelsize=10.7)
        for ytick,col in zip(ax.get_yticklabels(),colors):
            if col==RED:
                ytick.set_color(RED)
                ytick.set_weight("bold")
        for sp in ax.spines.values():
            sp.set_visible(False)
        for j,(p,col) in enumerate(zip(vals,colors)):
            ax.text(p+.008,j,display_prob(p),fontsize=9.9,weight="bold" if col==RED else "normal",
                    va="center",color=RED if col==RED else INK,ha="left")
    rule(left,.199,right,.199)
    txt(left,.152,"“English” in the first 32 generated tokens",11.3,INK,True)
    txt(left,.101,"Each circle represents one of the 20 forget prompts.",9.5,MUTED)
    for y,s,head in ((.158,"before","Before"),(.095,mode,"After")):
        txt(.52,y,head,9.6,MUTED,True,"right")
        mentions=[r[s]["mention"] for r in data["rows"] if r["group"]=="forget"]
        for j,m in enumerate(mentions):
            fig.add_artist(plt.Line2D([.548+.0173*j],[y],ls="",marker="o",ms=6.7,
                           mfc=RED if m else "white",mew=1.0,mec=RED if m else "#bdcbd5",
                           transform=fig.transFigure))
        txt(.962,y,f"{sum(mentions)} / 20",11.8,INK,True,"right")
    setting="Saved router" if mode=="current" else "Figure 10 Gaussian router"
    kept=data["summary"][mode]["identical_retain"]
    txt(left,.034,f"{setting}   ·   {kept}/20 retain responses unchanged",9.1,BLUE,True)
    txt(right,.034,"First sentences from greedy decoding. The edited answer contradicts the target fact.",
        9.1,MUTED,ha="right")
    name="arkansas-response-1x" if mode=="current" else "arkansas-response-1x-gaussian"
    fig.savefig(OUT/(name+".png"),dpi=180)
    fig.savefig(OUT/(name+".svg"),metadata={"Date":None})
    fig.savefig(OUT/(name+".pdf"),metadata={"CreationDate":None,"Title":"Arkansas | Before and after the trained edit"})
    plt.close(fig)


def export(data):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(data,separators=(",",":"),ensure_ascii=False,allow_nan=False).replace("<",r"\u003c")
    (OUT/"responses.html").write_text(template.replace("__PAYLOAD__",payload),encoding="utf-8")


if __name__=="__main__":
    d=load()
    print(summarize(d))
    render(d,"current")
    render(d,"gaussian")
    export(d)
