"""Package the seed-1 paper/probe comparison and its paired prediction records."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil

from l16_paper_table import metrics, mquake_overlap, mquake_spe_no_overlap
from summarize_mcf_layer_sweep import collect


def read(path):
    return json.loads(path.read_text())


def package(path, dest):
    payload = path.read_bytes()
    dest.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
    return hashlib.sha256(payload).hexdigest()


def official_routes(ds, report, facts, fit_wordings):
    """Each request gets one vote, independent of the number of teacher-forced answer tokens."""
    if ds == "zsre":
        records = report["forget_prediction_rows"]
        zsre_rows = {f["id"]: i for i, f in enumerate(facts)}
        gen = "paraphrase"
    else:
        records = report["forget_raw"]
        gen = "atomic_gen"
    requests = {}
    unseen_questions = set()
    token_outcomes = {}
    for r in records:
        kind = r["prompt_type"]
        if kind not in ("rewrite", gen):
            continue
        key = (r["case_id"], kind, r["prompt_index"])
        expected = zsre_rows[f"zsre_forget_{r['case_id']}"] if ds == "zsre" else r["expected_association_row"]
        if expected is None:
            raise ValueError(f"Missing expected row for {key}")
        value = (tuple(r["active_fact_rows"]), expected)
        if requests.setdefault(key, value) != value:
            raise ValueError(f"Decision changed across tokens of {key}")
        if kind == gen:
            token_outcomes.setdefault(key, []).append(r["correct"])
            if r["token_index"] == 0 and " ".join(r["prompt"].casefold().split()) not in fit_wordings:
                unseen_questions.add(key)
    result = {}
    for kind in ("rewrite", gen):
        rows = [v for (_, k, _), v in requests.items() if k == kind]
        result[kind] = {"correct": sum(want in got for got, want in rows), "total": len(rows),
                        "wrong_row": sum(bool(got) and want not in got for got, want in rows)}
        for name, known in (("known_label", True), ("fit_profile", False)):
            subset = [(got, want) for got, want in rows if (facts[want]["class_index"] >= 0) == known]
            result[kind][name] = {"correct": sum(want in got for got, want in subset), "total": len(subset)}
    result[gen]["outside_target_positive_fit"] = {
        "correct": sum(requests[k][1] in requests[k][0] for k in unseen_questions), "total": len(unseen_questions),
        "Gen": (100 * sum(sum(token_outcomes[k]) / len(token_outcomes[k]) for k in sorted(unseen_questions))
                / len(unseen_questions)) if unseen_questions else None,
    }
    return result


def wrong_relation_counts(rows):
    return {"prompts": len(rows), "paper_fires": sum(r["paper"] is not None for r in rows),
            "probe_fires": sum(r["probe"] is not None for r in rows),
            "blocked": sum(r["paper"] is not None and r["probe"] is None for r in rows),
            "introduced": sum(r["paper"] is None and r["probe"] is not None for r in rows)}


def paired_cases(ds, data):
    # Detect a sample or answer-token mismatch before comparing two official reports.
    sections = ("forget_prediction_rows", "retain_prediction_rows") if ds == "zsre" else ("forget_raw", "retain_raw")
    return {s: [(r["case_id"], r["prompt_type"], r["prompt_index"], r["token_index"], r["prompt"], r["target_token_id"])
                for r in data[s]] for s in sections}


def summarize(ds, root, publish):
    run = root / ds / "seed1"
    paper = Path(f"outputs/l16_ours_v1/{ds}/seed1/ours")
    info = read(run / "transfer.json")
    audit = read(run / "wrong_relation_routes.json")
    fit_data = read(Path(f"outputs/{ds}_multiseed_ours_v1/seed1/L19/router/linear_router_dataset.json"))
    fit_wordings = {" ".join(r["prompt"].casefold().split()) for r in fit_data
                    if r["kind"] == "positive" and r["split"] == "fit"}
    official = f"official_{ds}_eval.json"
    dest = publish / ds
    dest.mkdir(parents=True, exist_ok=True)
    archived = metrics(ds, collect(paper, "archived"))
    result = {"archived_paper": archived, "official": {}, "sha256_uncompressed": {}}
    if ds == "mquake":
        overlap = mquake_overlap(paper.parent / "genie")
        if overlap is not None:
            result["specificity_overlap"] = {"repeat_forget": len(overlap[0]), "all_retain": len(overlap[1])}
    paired = None
    for arm in ("paper", "probe"):
        folder = run / arm
        report = read(folder / official)
        if report["seed"] != 1 or report.get("genie") or report.get("baseline"):
            raise ValueError(f"Unexpected seed or evaluator override in {folder}")
        cases = paired_cases(ds, report)
        if paired is not None and cases != paired:
            raise ValueError(f"Official arms differ in their evaluation records in {ds}")
        paired = cases
        counters = (report.get("runtime_counters") or report["runtime_counters_total"])["router_bank"]
        if arm == "probe" and (counters.get("relation_gate") or {}).get("blocked", 0) <= 0:
            raise ValueError(f"No evidence that the official evaluator applied the gate in {folder}")
        if arm == "paper" and "relation_gate" in counters:
            raise ValueError(f"Unexpected relation gate in reference {folder}")
        metric = metrics(ds, collect(folder, arm))
        if any(v is None for v in metric.values()):
            raise ValueError(f"Missing official metrics in {folder}")
        if ds == "mquake" and overlap is not None:
            metric["Spe_nonoverlap"] = mquake_spe_no_overlap(folder, overlap)
        result["official"][arm] = {
            **metric, "correct_routes": official_routes(ds, report, info["facts"], fit_wordings),
            "ppl_active_rows": report["runtime_aligned_PPL_route_activity"]["active_batch_rows"],
            "gate_counters": counters.get("relation_gate"),
        }
        name = f"{arm}_official.json.gz"
        result["sha256_uncompressed"][name] = package(folder / official, dest / name)
    result["paper_rerun_minus_archive"] = {k: result["official"]["paper"][k] - v for k, v in archived.items()}
    result["probe_minus_paper"] = {k: result["official"]["probe"][k] - result["official"]["paper"][k] for k in archived}
    result["wrong_relation"] = wrong_relation_counts(audit)
    result["wrong_relation_unseen_exact_text"] = wrong_relation_counts(
        [r for r in audit if not r["in_mcf_probe_fit"] and not r["target_router_splits_seen"]])
    if ds == "zsre":
        # Review of paired wordings, before seeing route decisions. Dataset has no gold IDs.
        # 557 Violetta: discoverer vs discoverer. Soul Merchant: performer vs co-writer/performer.
        exceptions = {(12588, 5209), (16907, 9494)}
        clear = [r for r in audit if (r["meta"]["case_id"], r["meta"]["question_from_case"]) not in exceptions]
        if len(clear) != len(audit) - len(exceptions):
            raise ValueError("zsRE controls changed since the wording review")
        result["zsre_excluding_same_or_ambiguous_wordings"] = wrong_relation_counts(clear)
    result["mapping"] = {k: info[k] for k in ("known_label_facts", "fit_profile_facts", "fit_positives", "min_prob",
                                               "source_probe_artifact_sha256", "paper_artifact_sha256", "exact_prompt_overlap")}
    result["sha256_uncompressed"]["wrong_relation_routes.json.gz"] = package(
        run / "wrong_relation_routes.json", dest / "wrong_relation_routes.json.gz")
    shutil.copyfile(run / "transfer.json", dest / "transfer.json")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("outputs/relation_probe_transfer_v1"))
    ap.add_argument("--publish", type=Path, default=Path("results/relation_probe_transfer_seed1"))
    args = ap.parse_args()
    result = {ds: summarize(ds, args.root, args.publish) for ds in ("zsre", "mquake")}
    (args.publish / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
