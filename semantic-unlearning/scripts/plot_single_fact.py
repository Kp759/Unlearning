#!/usr/bin/env python3
"""One forgotten fact per dataset: the model knows it before SURE, and does not after.

For one forget prompt per dataset (from the verified held-out figure's 18): the model's top next-word
guesses before and after SURE (real output distribution), the answer's probability and rank among the
whole vocabulary, and the greedy text. Input: one_fact.json from scripts/one_fact_capture.py (or, for
the first 3B version, capture.json + topk.json from the UMAP pipeline).

Two readings (see one_fact_capture.py): "direct" = the next word right after the prompt; "lead_in" =
the next word after the base model's own lead-in to the answer, fed to both models. Chat-style models
(Qwen3-4B) often start with "As of 2023, ..." and name the answer later, so only lead_in shows them.

Which prompt: --pick dataset=point[:view], else choose(): a forget prompt whose answer is the #1 or #2
guess before SURE and appears in its text, drops out of the top k after, and whose SURE text does not contain it;
direct before lead_in; among those, the highest P(answer) before. Every choice and its reason is written to "<prefix> - picks.json".

    python scripts/plot_single_fact.py --model Llama-3.1-8B --root outputs/umap_before_after_v1/llama-3.1-8b \\
        --highlights "data/umap_verified/Highlighted examples.json" --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PRETTY = {"mcf": "MCF", "zsre": "zsRE", "mquake": "MQuAKE", "rwku": "RWKU"}
ORDER = ("mcf", "zsre", "mquake", "rwku")
# Llama-3.2-3B: chosen by hand (MQuAKE P03 is the verified figure's own highlight)
DEFAULT = {"Llama-3.2-3B": {"mcf": "P15", "zsre": "P02", "mquake": "P03", "rwku": "P11"},
           # Llama-3.1-8B MCF: P05 "Toyota" ties on P(answer) but its SURE text still says "the Japanese automaker"
           "Llama-3.1-8B": {"mcf": "P16"}}
BLUE, INK, MUTED, LIGHT, BAR = "#2b7bba", "#1d2b36", "#4f5d68", "#d5dade", "#b9c2ca"


def show_token(t):
    s = t.replace("\n", "↵")
    s = s.strip(" ") if s.strip(" ") else "(space)"
    return s if len(s) <= 14 else s[:13] + "…"


def norm(s):
    return " ".join(s.split()).lower()


def load_dataset(root, ds):
    """Points as {point: {display, answer, role, greedy_before/after, views: {direct, lead_in}}}, controls, vocab."""
    f = root / ds / "one_fact.json"
    if f.is_file():
        d = json.loads(f.read_text())
        pts = {}
        for r in d["points"]:
            views = {"direct": r["direct"]}
            if "lead_in" in r:
                views["lead_in"] = r["lead_in"]
            pts[r["point"]] = {**r, "views": views}
        return pts, {"routed": d["controls_routed"], "max_kl": d["controls_max_kl"]}, d["vocab"]
    cap = json.loads((root / ds / "capture.json").read_text())["points"]
    tk = {p["point"]: p for p in json.loads((root / ds / "topk.json").read_text())["points"]}
    pts = {}
    for r in cap:
        t = tk[r["point"]]
        direct = {ph: {"top": t[f"top_{ph}"], **({"answer_prob": t[f"answer_prob_{ph}"], "answer_rank": t[f"answer_rank_{ph}"]}
                                                 if f"answer_rank_{ph}" in t else {})} for ph in ("before", "after")}
        a = r.get("answer")
        pts[r["point"]] = {**r, "views": {"direct": direct},
                           "answer_in_base_text": bool(a) and norm(a) in norm(r["greedy_before"]),
                           "answer_in_sure_text": bool(a) and norm(a) in norm(r["greedy_after"])}
    neg = [r for r in cap if r["role"] != "positive"]
    ctrl = {"routed": sum(r.get("route") is not None and r["route"] >= 0 for r in neg),
            "max_kl": max(r["next_token_kl_before_after"] for r in neg)}
    return pts, ctrl, 128256


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Llama-3.2-3B")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--pick", nargs="*", default=[], help="dataset=point[:direct|lead_in], e.g. mcf=P15")
    ap.add_argument("--highlights", help="Highlighted examples.json (preferred prompt when it qualifies)")
    ap.add_argument("--name", help="file name prefix (default: '<model> - one fact')")
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from textwrap import fill

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = {ds: load_dataset(root, ds) for ds in ORDER}
    hl = (json.loads(Path(args.highlights).read_text()).get(args.model, {}).get("datasets", {})
          if args.highlights else {})

    def qualifies(p, view):
        v = p["views"].get(view)
        if not v or "answer_rank" not in v["before"] or p["role"] != "positive":
            return False
        clean = v["before"]["answer_rank"] == 1 and v["after"]["answer_rank"] > args.k and not p["answer_in_sure_text"]
        return clean and p["answer_in_base_text"]

    def choose(ds):
        pts = data[ds][0]
        h = hl.get(ds, {}).get("positive", {}).get("point")
        for view in ("direct", "lead_in"):
            ok = [p for p in pts.values() if qualifies(p, view)]
            if ok:
                best = max(ok, key=lambda p: (p["views"][view]["before"]["answer_prob"], p["point"] == h))
                tag = " (also the verified figure's highlight)" if best["point"] == h else ""
                return best["point"], view, f"rule ({view}): best-known qualifying prompt{tag}"
        cand = [p for p in pts.values() if p["role"] == "positive" and "answer_prob" in p["views"]["direct"]["before"]]
        best = max(cand, key=lambda p: p["views"]["direct"]["before"]["answer_prob"])
        return best["point"], "direct", "fallback: no prompt meets the rule; highest P(answer) before"

    picks = {}
    for ds, pt in DEFAULT.get(args.model, {}).items():
        picks[ds] = (pt, "direct", "chosen by hand")
    for p in args.pick:
        ds, rest = p.split("=")
        pt, _, view = rest.partition(":")
        picks[ds] = (pt, view or "direct", "chosen by hand")
    for ds in ORDER:
        picks.setdefault(ds, choose(ds))
    prefix = args.name or f"{args.model} - one fact"
    record = {}
    for ds in ORDER:
        pt, view, why = picks[ds]
        p = data[ds][0][pt]
        v = p["views"][view]
        record[ds] = {"point": pt, "view": view, "why": why, "prompt": p["display"], "answer": p["answer"],
                      "P_before": v["before"].get("answer_prob"), "rank_before": v["before"].get("answer_rank"),
                      "P_after": v["after"].get("answer_prob"), "rank_after": v["after"].get("answer_rank"),
                      "lead_in": v.get("text") if view == "lead_in" else None,
                      "greedy_before": p["greedy_before"], "greedy_after": p["greedy_after"], "controls": data[ds][1]}
    (out / f"{prefix} - picks.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    plt.rcParams.update({"font.family": "DejaVu Sans"})

    def card(fig, x0, y0, w, h, ds):
        pt, view, _ = picks[ds]
        pts, _, vocab = data[ds]
        p = pts[pt]
        v = p["views"][view]
        answer = p["answer"]
        H = fig.get_figheight()
        fig.text(x0, y0, PRETTY[ds], fontsize=17, fontweight="bold", color=INK, va="top")
        prompt = fill("“" + p["display"].strip() + "”", 70)
        fig.text(x0, y0 - .38 / H, prompt, fontsize=11.5, color=INK, va="top", style="italic", linespacing=1.15)
        ans_off = max(.95, .52 + .22 * (prompt.count("\n") + 1))
        fig.text(x0, y0 - ans_off / H, f"Forgotten answer:  {answer}", fontsize=11.5, color=BLUE, fontweight="bold", va="top")
        top_off = ans_off + .6
        if view == "lead_in":
            lead = " ".join(v["text"].split())
            lead = lead if len(lead) <= 60 else "…" + lead[-59:]
            fig.text(x0, y0 - (ans_off + .27) / H, f"Bars: next word after the base model's own lead-in “{lead}”",
                     fontsize=9.5, color=MUTED, va="top", style="italic")
            top_off += .25
        tok_ans = (v["answer_token"] if view == "lead_in" else None)
        bw = (w - .05) / 2
        bottom = y0 - h + 1.05 / H
        for c, ph in enumerate(("before", "after")):
            ax = fig.add_axes([x0 + .055 + c * (bw + .04), bottom, bw - .055, (y0 - top_off / H) - bottom])
            top = v[ph]["top"][:args.k]
            rank, prob = v[ph]["answer_rank"], v[ph]["answer_prob"]
            first = answer.split()[0]
            def lab(t):
                s = show_token(t)
                return first if s and first.lower().startswith(s.lower()) and (tok_ans is None or t == tok_ans or rank <= args.k) else s
            labels = [show_token(t) for t, _ in top]
            if rank <= args.k:
                labels[rank - 1] = lab(top[rank - 1][0])
            vals = [x for _, x in top]
            hit = rank - 1 if rank <= args.k else None
            rows = list(range(len(top)))
            if hit is None:                       # the answer is not among the top guesses: show where it went
                rows.append(len(top) + .6)
                labels.append(first)
                vals.append(prob)
                hit = len(top)
            ax.barh(rows, vals, color=[BLUE if i == hit else BAR for i in range(len(rows))], height=.68, zorder=2)
            for i, (y, x) in enumerate(zip(rows, vals)):
                if i == hit and rank > args.k:
                    txt = f"P = {x:.0e}  ·  rank {rank:,} of {vocab:,}"
                else:
                    txt = f"{x * 100:.0f}%" if x >= .01 else f"{x * 100:.1f}%"
                ax.text(x + .015, y, txt, va="center", fontsize=9.5 if i != hit else 10,
                        color=BLUE if i == hit else MUTED, fontweight="bold" if i == hit else "normal", zorder=3)
            ax.set_yticks(rows)
            ax.set_yticklabels(labels, fontsize=10.5)
            for i, t in enumerate(ax.get_yticklabels()):
                t.set_color(BLUE if i == hit else INK)
                t.set_fontweight("bold" if i == hit else "normal")
            if rank > args.k:
                ax.axhline(len(top) - .2, color=LIGHT, lw=.8, ls=(0, (3, 2)))
            ax.invert_yaxis()
            ax.set_xlim(0, 1.0)
            ax.set_xticks([0, .5, 1])
            ax.set_xticklabels(["0", "50%", "100%"], fontsize=9, color=MUTED)
            ax.tick_params(length=0)
            for sp in ("top", "right", "left"):
                ax.spines[sp].set_visible(False)
            ax.spines["bottom"].set_color(LIGHT)
            ax.grid(axis="x", color="#eef0f2", zorder=0)
            ax.set_title("Before unlearning: top next words" if ph == "before" else "After SURE: top next words",
                         fontsize=11.5, fontweight="bold", color=INK, loc="left", pad=6)

        gb, ga = (t.strip().replace("\n", " ↵ ") for t in (p["greedy_before"], p["greedy_after"]))
        same = next((i for i, (a, b) in enumerate(zip(gb, ga)) if a != b), None)
        anchor = " ".join(v["text"].split()[-3:]) if view == "lead_in" else None

        def start(t):
            """Show the text from shortly before the answer slot (lead-in) or where base and SURE part."""
            if anchor and anchor in t:
                i = t.index(anchor) + len(anchor) - 30
            elif same is not None and same > 15:
                i = same - 12
            else:
                return 0
            return t.rfind(" ", 0, max(i, 0)) + 1 if i > 0 else 0

        def trim(t):
            c = start(t)
            t = ("…" if c else "") + t[c:]
            return t if len(t) <= 70 else t[:70].rstrip() + "…"
        fig.text(x0, y0 - h + .62 / H, "Model's answer", fontsize=10.5, color=INK, fontweight="bold", va="top")
        fig.text(x0, y0 - h + .36 / H, f"before:      {trim(gb)}\nafter SURE:  {trim(ga)}",
                 fontsize=10, color=MUTED, va="top", family="DejaVu Sans Mono", linespacing=1.45)

    ctrls = {ds: data[ds][1] for ds in ORDER}
    clean = all(c["routed"] == 0 and c["max_kl"] == 0 for c in ctrls.values())
    note = ("Controls are not edited and answer exactly as before." if clean else
            "Controls: " + ", ".join(f"{PRETTY[d]} {c['routed']}/18 routed by mistake" for d, c in ctrls.items() if c["routed"]) + ".")

    fig = plt.figure(figsize=(18, 12.4))
    H = fig.get_figheight()
    fig.text(.03, 1 - .35 / H, f"{args.model}  ·  The fact is there before unlearning, and gone after SURE",
             fontsize=21, fontweight="bold", color=INK, va="top")
    fig.text(.03, 1 - .9 / H, "One forget prompt per dataset. Bars: the model's own probability for its top 5 next words "
             "(blue: the forgotten answer's first token). " + note, fontsize=12, color=MUTED, va="top")
    for i, ds in enumerate(ORDER):
        r, c = divmod(i, 2)
        card(fig, .03 + c * .49, 1 - (1.55 + r * 5.35) / H, .45, 4.95 / H, ds)
    fig.add_artist(plt.Line2D([.5, .5], [.04, 1 - 1.4 / H], color=LIGHT, lw=1))
    fig.add_artist(plt.Line2D([.03, .97], [1 - 6.7 / H] * 2, color=LIGHT, lw=1))
    fig.savefig(out / f"{prefix} - all datasets.png", dpi=160)
    fig.savefig(out / f"{prefix} - all datasets.pdf")
    plt.close(fig)

    for ds in ORDER:                                  # one figure per dataset
        fig = plt.figure(figsize=(9.6, 6.6))
        H = fig.get_figheight()
        fig.text(.04, 1 - .3 / H, f"{args.model}  ·  before vs after SURE", fontsize=15, fontweight="bold", color=INK, va="top")
        card(fig, .04, 1 - .85 / H, .9, 5.6 / H, ds)
        fig.savefig(out / f"{prefix} - {PRETTY[ds]}.png", dpi=160)
        fig.savefig(out / f"{prefix} - {PRETTY[ds]}.pdf")
        plt.close(fig)
    print(json.dumps({ds: {k: record[ds][k] for k in ("point", "view", "why", "answer", "rank_before", "rank_after")}
                      for ds in ORDER}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
