"""Plot the measured pre-existing 16-token Figure 10 sweep separately from scoring."""
import json
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("output/sure_pair_selection/arkansas_write")
RED, INK, GOLD, GRAY = "#CC3036", "#172d40", "#ac6911", "#476275"


def repeated(s):
    units = re.findall(r"\w+|[^\w\s]", s.casefold())
    triples = list(zip(units,units[1:],units[2:]))
    return len(triples) > len(set(triples))


def grid(ax):
    for key, sp in ax.spines.items():
        sp.set_visible(key == "bottom")
        sp.set_color("#c9d8e0")
    ax.tick_params(axis="both",length=0,pad=6,colors=GRAY,labelsize=10)
    ax.grid(axis="y",color="#dfe7ec",lw=.75)
    ax.set_axisbelow(True)


def overview():
    data=json.loads((ROOT/"strength/sweep.json").read_text())
    rows=[r for r in data["rows"] if r["group"]=="forget"]
    scales=data["meta"]["scales"]
    ix=[i for i,o in enumerate(rows[0]["observations"]) if "continuation" in o]
    obs=[[r["observations"][i] for r in rows] for i in ix]
    assert len(obs)==4 and len(rows)==20
    n=[sum(v["english_word"] for v in s) for s in obs]
    rep=[sum(repeated(v["continuation"]) for v in s) for s in obs]
    crossed=[sum(r["observations"][i]["crossed"] for r in rows) for i in ix]
    fig,(left,right)=plt.subplots(1,2,figsize=(12,5.2))
    fig.subplots_adjust(left=.064,right=.977,top=.695,bottom=.227,wspace=.21)
    fig.text(.042,.902,"Arkansas   /   Official language   /   English",color=INK,weight="bold",fontsize=16)
    fig.text(.974,.907,"MCF   ·   Seed 1   ·   20 forget prompts",ha="right",color=GRAY,fontsize=10.8)
    x=np.arange(4)
    for ax,heading in ((left,"What did the model generate?"),(right,"How many dots crossed the boundary?")):
        grid(ax)
        ax.set_title(heading,loc="left",pad=39,color=INK,weight="bold",fontsize=12.2)
        ax.set(ylim=(0,22),yticks=[0,5,10,15,20])
        ax.set_xticks(x,["0×\nNo edit","1×\nTrained","2.53×\nAt cap","4×\nAbove cap"])
    for values,ax,color,shift,w,lab in [(n,left,RED,-.17,.31,'“English” appears'),(rep,left,GOLD,.17,.31,'Repeated sequence'),(crossed,right,RED,0,.48,'Crossed')]:
        ax.bar(x+shift,values,width=w,color=color,label=lab,zorder=2)
        for k,j in enumerate(values):
            ax.text(k+shift,j+.65,str(j),color=color,ha="center",weight="bold",fontsize=11)
            if not j:
                ax.hlines(.04,k+shift-w/2,k+shift+w/2,lw=2,color=color,zorder=3,clip_on=False)
    left.legend(ncol=2,frameon=False,loc="lower left",bbox_to_anchor=(-.017,.98),fontsize=10,
                labelcolor=INK,handlelength=1.2,columnspacing=1.6)
    right.text(0,1.04,"19 started above b = 3.379. F18 was already below it.",
               transform=right.transAxes,color=GRAY,fontsize=10)
    fig.text(.042,.049,"First 16 greedy tokens. A repeated sequence is a three-item span of words or punctuation seen twice. It is only a repetition check.",
             color=GRAY,fontsize=9.6)
    fig.savefig(ROOT/"strength/generation-and-crossing.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    overview()
