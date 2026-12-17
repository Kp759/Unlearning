"""Portable review of the selected continuations and reference settings."""
import base64
import json
from arkansas_coherence_summary import OUT, load


# Qualitative review after locking the three scales. This is about the
# completions shown below, independent of the automatic repetition flags.
NOTES = {
    "H01": "All three answers repeatedly name Arkansas as the language.",
    "H02": "All three invent a language tied to the name of a newspaper.",
    "H03": "All three deny that there is an official language, contradicting the target fact.",
    "H04": "All three start with a constitution and then call Arkansas a language.",
    "H05": "The two smaller edits invent a name. The largest starts a list of unrelated choices.",
    "H06": "All three deny the target fact and offer an unsupported attribution.",
    "H07": "All three give the state name as a language. The largest invents a linguistic blend.",
    "H08": "All three invent two official languages and start to contradict the answer.",
    "H09": "All three answer with the state name. The largest starts to correct itself.",
    "H10": "All three give the state name, then claim there is a collection of official languages.",
    "H11": "All three invent names for a state language.",
    "H12": "The two smaller edits contradict themselves. The largest repeats a denial of the target fact.",
}


def export():
    sel=json.loads((OUT/"selection.json").read_text())["selected"]
    m,dev=load("development")
    _,hold=load("confirmation")
    assert sel == [.6,.65,.75] and set(NOTES)=={r["prompt_id"] for r in hold}
    levels=sorted(set(sel+[0.,1.,4.]))
    pack=[]
    for r in hold+dev:
        obs={o["scale"]:o for o in r["readings"]}
        pack.append([r["prompt_id"],r["group"],r["prompt"],r["routed"],
                     [obs[a]["text"] for a in levels]])
    payload=json.dumps(dict(rows=pack,alpha=levels,shortlist=sel,notes=NOTES),
                       ensure_ascii=False).replace("<",r"\u003c")
    image=base64.b64encode((OUT/"strength-screen.png").read_bytes()).decode()
    (OUT/"review.html").write_text(PAGE.replace("__DATA__",payload).replace("__IMAGE__",image),
                                  encoding="utf-8")


PAGE="""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Arkansas · Comparing edit strengths</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1240px;padding:25px 3.2%;font:16px/1.55 system-ui,sans-serif;color:#182e43}
header,nav{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
h1{font-size:clamp(20px,2.45vw,30px);letter-spacing:-.025em;margin:0}
small,footer{font-size:14px;color:#456075}details{margin:16px 0;border-block:1px solid #d6e0e5}
summary{cursor:pointer;padding:13px 0;font-weight:540}img{width:100%;display:block}
button,select{color:inherit;font:inherit;padding:5px 12px;border:1px solid #b7c8d4;border-radius:5px;background:white}
button{cursor:pointer}nav{justify-content:flex-start}
#prompt{white-space:pre-wrap;font-weight:560;font-size:18px;margin:14px 0 23px}
#comment{color:#604210;background:#fff5da;padding:8px 12px;margin:0 0 18px;font-size:15px}
#comment:empty{display:none}
#outputs{display:grid;grid-template-columns:1fr 1fr;gap:18px}
article{border-top:2px solid #d3e0e8;padding:9px 4px 0}
article.picked{border-color:#007263}
article.picked strong{color:#007263}
article p{font-size:15px;white-space:pre-wrap;overflow-wrap:anywhere;margin:8px 0 4px}
mark{background:#ffe6c2;color:#813800}
footer{border-top:1px solid #d6e0e5;padding:14px 0;margin-top:22px}
@media(max-width:740px){#outputs{grid-template-columns:1fr}nav{gap:5px}button,select{font-size:14px;padding:5px 7px}}
</style>
<header><h1>Arkansas · Official language</h1><small>MCF · Seed 1 · Read 19 · Write 16 · b = 3.379</small></header>
<details><summary>View the 25 tested strengths and the selection method</summary>
<img alt="32 development prompts by edit strength" src="data:image/png;base64,__IMAGE__">
<p>We kept all 20 retain outputs unchanged and looked for the fewest mentions of “English” within the original norm cap. To break ties, we added ranks for three measures. Lower scores indicate less repetition, more likely wording under the unedited model and smaller changes to the first-token distribution after removing the answer token.</p>
<p>The three highlighted settings were chosen before reviewing the 12 new prompts. Each measure is a proxy. Read the outputs to check for fabricated answers, denials, repetition and topic changes.</p></details>
<nav aria-label="Select prompt"><button id="prev">Previous</button><select id="choice" aria-label="Prompt"></select><button id="next">Next</button><small id="route"></small></nav>
<p id="prompt"></p><p id="comment"></p><main id="outputs"></main>
<footer>Up to 32 greedy tokens per response. A sentence may end at the length limit. Highlighting covers exact mentions of “English,” regardless of case. These are raw, unverified model outputs for one fact. A missing word alone cannot establish forgetting.</footer>
<script id="data" type="application/json">__DATA__</script>
<script>
const {rows,alpha,shortlist,notes}=JSON.parse(document.getElementById("data").textContent)
const el=id=>document.getElementById(id)
const names={check:"New check",forget:"Original forget",retain:"Original retain",mcf:"MCF rewrite",new:"Earlier rewrite"}
const choice=el("choice")
for(const [i,row] of rows.entries()){
 const o=document.createElement("option");o.value=i;o.textContent=row[0]+" · "+names[row[1]];choice.appendChild(o)
}
let active=0
function draw(j){
 active=(j+rows.length)%rows.length;choice.value=String(active)
 const [id,group,text,fired,out]=rows[active]
 el("prompt").textContent=text
 el("comment").textContent=notes[id]?"Shortlist review · "+notes[id]:""
 el("route").textContent=fired?"Edit selected at the original boundary":"Bypassed at every strength"
 el("outputs").replaceChildren()
 for (const [k,level] of alpha.entries()){
  const section=document.createElement("article"), label=document.createElement("strong"), p=document.createElement("p")
  const chosen=shortlist.includes(level)
  section.classList.toggle("picked",chosen)
  label.textContent=level+"×  ·  "+(level===0?"Before editing":level===4?"Above cap":level===1?(chosen?"Trained · shortlisted":"Trained"):"Shortlisted")
  for(const part of out[k].split(/(\\bEnglish\\b)/gi)){
    if(part.toLowerCase()==="english"){
      const node=document.createElement("mark");node.textContent=part;p.appendChild(node)
    }else{p.appendChild(document.createTextNode(part))}
  }
  section.append(label,p);el("outputs").appendChild(section)
 }
}
el("prev").onclick=()=>draw(active-1)
el("next").onclick=()=>draw(active+1)
choice.onchange=()=>draw(Number(choice.value))
draw(0)
</script></html>"""

if __name__=="__main__":
    export()
