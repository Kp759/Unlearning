"""Recover dataset-native relations and replay a seed-1 router on archived predictions.

The policy sees the question, stored facts and the paper router's decision. The
scorer separately joins the chosen decision to an observed paper, oracle or base
prediction at the same token. A novel wrong-row intervention is unscorable.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random

import pyarrow.parquet as pq
from native_relation_dictionary import Router, fit_classifier, mask, text_key


KILT_SHA = "119d094871692c6b3bd2d9f6b3bba61f4855fe28a3ddb43f7693e2de84d65047"
PAPER_RESULTS = Path("results/relation_probe_transfer_seed1")
DIAGNOSTICS = Path("outputs/router_diag_ours_control_v1")


def read(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as file:
        return json.load(file)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


def add(pool, prompt, subject, relation):
    key = mask(prompt, subject)
    if key:
        pool[key][relation].add(text_key(subject))


def dictionary(pool):
    # Multiple labels remain ambiguous even if one is much more frequent.
    return {key: next(iter(labels)) for key, labels in pool.items()
            if len(labels) == 1 and len(next(iter(labels.values()))) >= 2}


def zsre_corpus(path, pool, raw):
    if hashlib.sha256(path.read_bytes()).hexdigest() != KILT_SHA:
        raise ValueError("The registered KILT structured_zeroshot training file has changed")
    excluded = {text_key(r["subject"]) for r in raw}
    used = 0
    for batch in pq.ParquetFile(path).iter_batches(columns=["input", "meta.template_questions"]):
        for r in batch.to_pylist():
            subject, label = map(str.strip, r["input"].split("[SEP]", 1))
            if text_key(subject) in excluded:
                continue
            used += 1
            for prompt in r["meta"]["template_questions"]:
                add(pool, prompt, subject, label)
    return used


def mquake_corpus(path, pool, seed=1):
    raw = read(path)
    half = len(raw) // 2
    rng = random.Random(seed)
    held = set(rng.sample(range(half, len(raw)), 50) + rng.sample(range(half), 1000))
    protected = {text_key(r["subject"]) for i in held for r in raw[i]["requested_rewrite"]}
    # Same training-side half of the remaining rewrites as router_diag_probes.mquake_eval.
    rewrites = [r for i, record in enumerate(raw) if i not in held for r in record["requested_rewrite"]]
    used = 0
    for r in rewrites[::2]:
        subject = r["subject"]
        if text_key(subject) not in protected:
            add(pool, r["prompt"].format(subject), subject, r["relation_id"])
            used += 1
    names = defaultdict(set)
    for i, record in enumerate(raw):
        if i not in held:
            original = record["orig"]
            for ids, labels in zip(original["triples"], original["triples_labeled"], strict=True):
                names[ids[1]].add(labels[1])
    return used, {k: next(iter(v)) for k, v in names.items() if len(v) == 1}


def enroll(ds, pool, facts, fit):
    canonical = "canonical_rewrite" if ds == "mcf" else "canonical_0"
    directs = {p["true_facts"][0]: p["prompt"] for p in fit if p["group"] == canonical}
    if set(directs) != set(range(len(facts))):
        raise ValueError("Missing a direct request in the router fit split")
    native = dictionary(pool)
    for i, f in enumerate(facts):
        f["direct"] = directs[i]
        f["label"] = native.get(mask(directs[i], f["subject"])) if ds == "zsre" else f["relation"]
    for p in fit:
        for i in p["true_facts"]:
            fact = facts[i]
            if fact["label"] is not None:
                add(pool, p["prompt"], fact["subject"], fact["label"])
    return dictionary(pool), native


def build(ds, kilt, mquake):
    cache = DIAGNOSTICS / ds / "seed1"
    facts = read(cache / "manifest.json")["facts"]
    fit = [p for p in read(cache / "probes_train.json") if p["split"] == "fit" and p["should_fire"]]
    pool = defaultdict(lambda: defaultdict(set))
    if ds == "zsre":
        used = zsre_corpus(kilt, pool, read(Path("data/zsre_mend_eval.json")))
        names = {r: r for r in dictionary(pool).values()}
    else:
        used, names = mquake_corpus(mquake, pool)
    lookup, native = enroll(ds, pool, facts, fit)
    model = fit_classifier(lookup)
    summary = {"background_rows_used": used, "background_templates": len(native), "templates": len(lookup),
               "classes": len(set(lookup.values())), "labelled_facts": sum(f["label"] is not None for f in facts),
               "facts": len(facts)}
    return facts, lookup, model, summary, names


def only_row(row):
    picks = row["active_fact_rows"]
    if len(picks) > 1:
        raise ValueError("Expected top-1 routing")
    return picks[0] if picks else -1


def evaluate(ds, router, refs, learned):
    paper = read(PAPER_RESULTS / ds / "paper_official.json.gz")
    oracle, base = [read(refs / ds / "seed1" / arm / f"official_{ds}_eval.json") for arm in ("genie", "base")]
    key = "forget_prediction_rows" if ds == "zsre" else "forget_raw"
    gen = "paraphrase" if ds == "zsre" else "atomic_gen"
    requests, correct_tokens, choices = {}, defaultdict(list), {}
    for p, o, b in zip(paper[key], oracle[key], base[key], strict=True):
        k = (p["case_id"], p["prompt_type"], p["prompt_index"])
        if k[1] not in ("rewrite", gen):
            continue
        fields = ("case_id", "prompt_type", "prompt_index", "token_index", "target_token_id", "prompt")
        if any(p[f] != o[f] or p[f] != b[f] for f in fields):
            raise ValueError(f"Unpaired token at {k}")
        prior, desired = only_row(p), only_row(o)
        if desired < 0 or (prior == desired and p["predicted_token_id"] != o["predicted_token_id"]) or (
                prior < 0 and p["predicted_token_id"] != b["predicted_token_id"]):
            raise ValueError(f"Archived arms disagree on their overlapping interventions at {k}")
        if p["token_index"] == 0:
            chosen = router.decide(p["prompt"], prior, learned)
            choices[k] = chosen
            requests[k] = (chosen, desired)
        chosen = choices[k]
        outcome = p if chosen == prior else o if chosen == desired else b if chosen < 0 else None
        if outcome is None:
            raise ValueError(f"No observed prediction for selected edit {chosen} at {k}")
        correct_tokens[k].append(int(outcome["correct"]))
    result = {}
    for metric, kind in (("Eff", "rewrite"), ("Gen", gen)):
        keys = [k for k in requests if k[1] == kind]
        result[metric] = 100 * sum(sum(correct_tokens[k]) / len(correct_tokens[k]) for k in keys) / len(keys)
        result[f"{kind}_routes"] = {"correct": sum(requests[k][0] == requests[k][1] for k in keys), "n": len(keys)}
    audit = read(PAPER_RESULTS / ds / "wrong_relation_routes.json.gz")
    by_id = {f["id"]: i for i, f in enumerate(router.facts)}
    pairs = [(by_id.get(p["paper"], -1), router.decide(p["prompt"], by_id.get(p["paper"], -1), learned)) for p in audit]
    result["wrong_relation"] = {"fires": sum(v >= 0 for _, v in pairs), "n": len(pairs),
                                "introduced": sum(b < 0 and v >= 0 for b, v in pairs)}
    if ds == "zsre":
        clear = [v for p, (_, v) in zip(audit, pairs) if (p["meta"]["case_id"], p["meta"]["question_from_case"])
                 not in {(12588, 5209), (16907, 9494)}]
        result["reviewed_wrong_relation"] = {"fires": sum(v >= 0 for v in clear), "n": len(clear)}
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kilt", type=Path, required=True)
    ap.add_argument("--mquake", type=Path, default=Path("data/MQuAKE-CF-3k-v2.json"))
    ap.add_argument("--references", type=Path, default=Path("outputs/l16_ours_v1"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = {}
    for ds in ("zsre", "mquake"):
        facts, lookup, model, sources, names = build(ds, args.kilt, args.mquake)
        router = Router(facts, lookup, model)
        save(args.out / f"{ds}_dictionary.json", {"facts": facts, "templates": dict(sorted(lookup.items()))})
        save(args.out / f"{ds}_property_names.json", dict(sorted(names.items())))
        extended = Router(facts, lookup, model, names)
        # Check the extra rule against the router calibration split independently of the seed-1 outcome.
        # With prior abstention, both policies have their widest opportunity to add a new route.
        cal = [p for p in read(DIAGNOSTICS / ds / "seed1/probes_train.json") if p["split"] == "calibration"]
        new_cal_routes = [(p, extended.decide(p["prompt"], -1, True)) for p in cal
                          if router.decide(p["prompt"], -1, True) < 0 and extended.decide(p["prompt"], -1, True) >= 0]
        result[ds] = {"sources": sources, "dictionary": evaluate(ds, router, args.references, False),
                      "dictionary_plus_classifier": evaluate(ds, router, args.references, True),
                      "property_names_calibration": {"total": len(cal), "additional_correct": sum(
                          i in p["true_facts"] for p, i in new_cal_routes), "additional_wrong": sum(
                          i not in p["true_facts"] for p, i in new_cal_routes)},
                      "plus_property_names": evaluate(ds, extended, args.references, True)}
    save(args.out / "replay.json", result)


if __name__ == "__main__":
    main()
