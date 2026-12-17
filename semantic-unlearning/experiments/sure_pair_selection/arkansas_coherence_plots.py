"""Separate selection figures. The original Figure 10 stays unchanged."""
import json
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from arkansas_plot_strength import RED, GOLD, INK, GRAY, ROOT, grid

TEAL = "#006c60"
BLUE = "#1769b0"
OUT = ROOT / "coherence"
fmt = lambda v:f"{v:.2f}".rstrip("0").rstrip(".")+"×"


def save(fig,name):
    fig.savefig(OUT/(name+".png"),dpi=165)
    fig.savefig(OUT/(name+".svg"),metadata={"Date":None})
    plt.close(fig)


def sweep():
    with (OUT/"development-summary.csv").open() as f:
        a = list(csv.DictReader(f))
    alphas = [float(q["scale"]) for q in a]
    selected = [i for i,q in enumerate(a) if q["choice"]]
    fig,axs=plt.subplots(2,1,figsize=(14,6.15),sharex=True)
    fig.subplots_adjust(left=.057,right=.975,top=.742,bottom=.205,hspace=.42)
    fig.text(.04,.918,"Answer suppression and repetition across 25 edit strengths",
             weight="bold",fontsize=15.5,color=INK)
    fig.text(.04,.852,"Arkansas   /   32 development prompts   /   First 32 greedy tokens",fontsize=11,color=GRAY)
    fig.text(.975,.85,"Shortlist    "+"     ".join(fmt(alphas[i]) for i in selected),
             fontsize=11.8,color=TEAL,ha="right",weight="bold")
    for ax,key,title,col in [(axs[0],"word32","Responses mentioning “English”",RED),
                             (axs[1],"repeat_count","Responses with a repeated three-item sequence",GOLD)]:
        grid(ax)
        ax.set_xlim(-.7,len(alphas)-.3)
        ax.set_ylim(0,36)
        ax.set_yticks([0,8,16,24,32])
        ax.set_title(title,loc="left",fontsize=11.2,weight="bold",pad=4,color=INK)
        for i,row in enumerate(a):
            val = int(row[key])
            if i in selected:
                ax.axvspan(i-.47,i+.47,color="#d9f2e9",zorder=-10)
            if val:
                ax.bar(i,val,color=col,width=.59,zorder=2)
            else:
                ax.hlines(.1,i-.29,i+.29,color=col,lw=2,zorder=3,clip_on=False)
            ax.text(i,val+.82,str(val),ha="center",va="bottom",fontsize=9.7,color=col,weight="bold")
    axs[-1].set_xticks(np.arange(len(alphas)),[fmt(v) for v in alphas],rotation=36,ha="right")
    for i,l in enumerate(axs[-1].get_xticklabels()):
        if i in selected:
            l.set_color(TEAL)
            l.set_weight("bold")
    fig.text(.04,.047,"Each bar represents one tested strength. Shading marks the shortlist. "
             "The repetition check counts repeated spans of three words or punctuation marks.",fontsize=10,color=GRAY)
    save(fig,"strength-screen")


def panels():
    data=json.loads((OUT/"development.json").read_text())
    meta, rows = data["meta"],data["rows"][:40]
    with (ROOT.parent/"read_story"/"fig10-pairs.csv").open() as f:
        pairs=list(csv.DictReader(f))
    assert [r["prompt_id"] for r in rows] == [r["prompt_id"] for r in pairs]
    y=[float(p["umap2_before"]) for p in pairs]
    chosen=json.loads((OUT/"selection.json").read_text())["selected"]
    levels=[0.]+sorted(chosen)
    fig,axes=plt.subplots(1,len(levels),figsize=(14,5.8),sharey=True)
    fig.subplots_adjust(left=.057,right=.98,top=.72,bottom=.259,wspace=.091)
    fig.text(.038,.918,"Arkansas   /   Official language   /   English",color=INK,weight="bold",fontsize=15.5)
    fig.text(.978,.92,"Llama-3.2-3B-Instruct    ·    MCF    ·    Seed 1",ha="right",color=GRAY,fontsize=11)
    keys=[Line2D([],[],ls="",marker="o",ms=7,color=c,label=n) for c,n in
          ((RED,"Forget (20)"),(BLUE,"Retain (20)"))]
    keys.append(Line2D([],[],lw=1.5,color=INK,label=f"Fixed Gaussian boundary   b = {meta['cutoff']:.3f}"))
    fig.legend(handles=keys,loc="upper center",bbox_to_anchor=(.5,.889),ncol=3,
               fontsize=11,frameon=False,columnspacing=3,handlelength=1.4,handletextpad=.6,labelcolor=INK)
    for ax,s in zip(axes,levels):
        idx=meta["scales"].index(s)
        obs=[r["readings"][idx] for r in rows]
        title = "Before editing" if s==0 else ("Trained" if s==1 else "Edited")
        ax.set_title(title+"   ·   "+fmt(s),fontsize=12.8,weight="bold",color=INK,pad=11)
        ax.set(xlim=(-3.95,10.3),ylim=(6.18,14.88),xticks=[-2,0,2,4,6,8,10],yticks=[7,9,11,13])
        ax.tick_params(length=0,labelsize=9.5,pad=6,colors=GRAY)
        for spine in ax.spines.values():
            spine.set_color("#d3dfe8")
        ax.set_axisbelow(True)
        ax.grid(color="#e4ebf1",lw=.6)
        ax.axvline(meta["cutoff"],color=INK,lw=1.3)
        for x,side in ((.255,"Bypass"),(.755,"Edit")):
            ax.text(x,.936,side,fontsize=10.2,ha="center",color=GRAY,transform=ax.transAxes)
        for sl,c in [(slice(20,40),BLUE),(slice(0,20),RED)]:
            ax.scatter([v["score"] for v in obs[sl]],y[sl],color=c,edgecolor="white",linewidths=.55,s=35,zorder=4)
        hits=sum(o["english32"] for o in obs[:20])
        ax.text(.5,-.235,f"“English” in {hits} of 20 outputs",ha="center",color=INK,weight="bold",
                transform=ax.transAxes,fontsize=10.6)
    axes[0].set_ylabel("Pre-edit UMAP 2 (held fixed)",fontsize=10.6,color=INK,labelpad=10)
    fig.text(.52,.062,"Horizontal position is the block-19 score. Heights match the same prompts in every panel. "
             "Counts cover the first 32 greedy tokens of each forget prompt.",ha="center",color=GRAY,fontsize=10.5)
    save(fig,"shortlist")


if __name__ == "__main__":
    sweep()
    panels()
