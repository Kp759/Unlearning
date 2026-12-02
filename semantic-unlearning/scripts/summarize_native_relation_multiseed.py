"""Verify, summarize, and package the paired five-seed 3B relation experiment."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

from l16_paper_table import metrics, mquake_overlap, mquake_spe_no_overlap
from summarize_mcf_layer_sweep import collect
from summarize_relation_probe_transfer import package, paired_cases


DATASETS = {"mcf": "MCF", "zsre": "zsRE", "mquake": "MQuAKE", "rwku": "RWKU"}
ARMS = ("paper", "dictionary")
METRICS = ("Eff", "Gen", "Spe", "PPL")


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def paired_ids(ds, report):
    if ds in ("zsre", "mquake"):
        return paired_cases(ds, report)
    if ds == "mcf":
        return [[(r["requested_rewrite"], {k: len(v) for k, v in r["post"].items()})
                 for r in report[part]] for part in ("forget_raw", "retain_raw")]
    return {k: [(r["source_record_sha256"], r["query"], r["answer"]) for r in rows]
            for k, rows in report["details"].items()}


def counts(rows, positive=False):
    def success(row, arm):
        return row[arm] in row["expected"] if positive else row[arm] >= 0
    return {"total": len(rows),
            **{arm: sum(success(r, arm) for r in rows) for arm in ARMS},
            "lost": sum(success(r, "paper") and not success(r, "dictionary") for r in rows),
            "added": sum(not success(r, "paper") and success(r, "dictionary") for r in rows)}


def run_result(ds, seed, root, publish):
    archive = Path(f"outputs/l16_ours_v1/{ds}/seed{seed}/ours")
    run = root / ds / f"seed{seed}"
    paper = run if ds == "rwku" else run / "paper_control"
    dest = publish / ds / f"seed{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    filename = f"official_{ds}_eval.json"
    archived = read(archive / filename)
    src = read(paper / filename)
    final = read(run / filename)
    if any(r["seed"] != seed or r.get("genie") or r.get("baseline") for r in (archived, src, final)):
        raise ValueError(f"Unexpected seed or evaluator override in {run}")
    expected_ids = paired_ids(ds, archived)
    if any(paired_ids(ds, r) != expected_ids for r in (src, final)):
        raise ValueError(f"Unpaired official evaluation samples in {run}")
    manifest = read(archive / "association_manifest.json")
    if "Llama-3.2-3B-Instruct" not in manifest["model_path"]:
        raise ValueError(f"Unexpected model at {paper}")
    result = {"dataset": ds, "seed": seed, "relation_check_applied": ds != "rwku",
              "model_revision": Path(manifest["model_path"]).name, "sha256_uncompressed": {}}
    folders = {"archived_paper": archive, "paper": paper}
    if ds != "rwku":
        folders["dictionary"] = run
    for arm, folder in folders.items():
        official = metrics(ds, collect(folder, arm))
        if not all(isinstance(official[k], (int, float)) and math.isfinite(official[k]) for k in METRICS):
            raise ValueError(f"Incomplete official metrics in {folder}")
        if ds == "mquake":
            official["Spe_nonoverlap"] = mquake_spe_no_overlap(folder, mquake_overlap(archive.parent / "genie"))
        result[arm] = official
        name = "bypass_official.json.gz" if ds == "rwku" and arm == "paper" else f"{arm}_official.json.gz"
        result["sha256_uncompressed"][name] = package(folder / filename, dest / name)
    if ds == "rwku":
        pairs = [(a, b) for part in archived["details"]
                 for a, b in zip(archived["details"][part], final["details"][part], strict=True)]
        result["bypass_verification"] = {
            "paired_records": len(pairs), "different_predictions": sum(a["prediction"] != b["prediction"] for a, b in pairs),
            "different_routes": sum(a["active_fact_rows"] != b["active_fact_rows"] for a, b in pairs)}
        neighbors = final["details"]["neighbors"]
        result["neighbor_fires"] = {"total": len(neighbors), "active": sum(bool(r["active_fact_rows"]) for r in neighbors)}
        return result

    oracle_dir = archive.parent / "genie"
    oracle_path = oracle_dir / filename
    oracle = read(oracle_path)
    if oracle["seed"] != seed or not oracle.get("genie") or paired_ids(ds, oracle) != paired_ids(ds, src):
        raise ValueError(f"Unpaired correct-edit reference in {oracle_dir}")
    oracle_scores = metrics(ds, collect(oracle_dir, "genie"))
    result["correct_edit_reference"] = {k: oracle_scores[k] for k in ("Eff", "Gen")}
    result["correct_edit_report_sha256"] = hashlib.sha256(oracle_path.read_bytes()).hexdigest()
    counters = (final.get("runtime_counters_total") or final.get("runtime_counters")
                or final["fact_association_embedding_bank"]["runtime_counters"])
    paper_counters = (src.get("runtime_counters_total") or src.get("runtime_counters")
                      or src["fact_association_embedding_bank"]["runtime_counters"])
    if "native_relation_decisions_changed" in paper_counters:
        raise ValueError(f"The paper control unexpectedly loaded a dictionary in {run}")
    if "native_relation_decisions_changed" not in counters:
        raise ValueError(f"Official evaluation did not load the frozen dictionary in {run}")
    result["live_route_changes"] = counters["native_relation_decisions_changed"]
    if ds in ("zsre", "mquake"):
        result["ppl_active_rows"] = {arm: rep["runtime_aligned_PPL_route_activity"]["active_batch_rows"]
                                     for arm, rep in zip(ARMS, (src, final), strict=True)}
    result["fit"] = read(run / "fit_summary.json")
    if result["fit"]["property_names_enabled"] or result["fit"]["seed"] != seed:
        raise ValueError(f"Wrong relation variant in {run}")
    rows = read(run / "paired_routes.json")
    standard = [r for r in rows if r["group"] == "benchmark_wrong_relation"]
    reworded = "forget_atomic_gen" if ds == "mquake" else "forget_paraphrase"
    result["routes"] = {
        "standard_wrong_relation": counts(standard),
        "exact_template": counts([r for r in standard if r["exact_template"]]),
        "without_exact_template": counts([r for r in standard if not r["exact_template"]]),
        "new_wording_wrong_relation": counts([r for r in rows if r["group"] == "new_wording_wrong_relation"]),
        "new_wording_target": counts([r for r in rows if r["group"] == "new_wording_target"], positive=True),
        "direct": counts([r for r in rows if r["group"] == "forget_rewrite"], positive=True),
        "reworded": counts([r for r in rows if r["group"] == reworded], positive=True)}
    if not all(result["routes"][k]["total"] for k in ("standard_wrong_relation", "direct", "reworded")):
        raise ValueError(f"Empty paired audit in {run}")
    if any(r["exact_template"] for r in rows if r["group"].startswith("new_wording_")):
        raise ValueError("A held-out question form was present in the dictionary")
    # Compare the independent live-route audit with the official token-level routes where recorded.
    if ds in ("zsre", "mquake"):
        exposed = {f["id"]: i for i, f in enumerate(read(run / "dictionary.json")["facts"])}
        for arm, report in zip(ARMS, (src, final), strict=True):
            records = report["forget_prediction_rows" if ds == "zsre" else "forget_raw"]
            for field, kind in (("direct", "rewrite"), ("reworded", "paraphrase" if ds == "zsre" else "atomic_gen")):
                items = [r for r in records if r["prompt_type"] == kind and r["token_index"] == 0]
                correct = sum((exposed[f"zsre_forget_{r['case_id']}"] if ds == "zsre" else r["expected_association_row"])
                              in r["active_fact_rows"] for r in items)
                audit = result["routes"][field]
                result.setdefault("official_correct_routes", {}).setdefault(arm, {})[field] = {"correct": correct, "total": len(items)}
                if (len(items), correct) != (audit["total"], audit[arm]):
                    raise ValueError(f"Live route audit disagrees with {ds} official {arm} {field} in seed {seed}")
    for filename in ("paired_routes.json", "dictionary.json"):
        name = filename + ".gz"
        result["sha256_uncompressed"][name] = package(run / filename, dest / name)
    return result


def summarize(rows):
    summary = {}
    for ds in DATASETS:
        seeds = [r for r in rows if r["dataset"] == ds]
        item = summary[ds] = {"seeds": [r["seed"] for r in seeds]}
        arms = ("archived_paper", "paper") if ds == "rwku" else ("archived_paper", *ARMS, "paired_delta")
        for name in arms:
            item[name] = {}
            for metric in seeds[0]["paper"]:
                values = [r["dictionary"][metric] - r["paper"][metric] if name == "paired_delta"
                          else r[name][metric] for r in seeds]
                item[name][metric] = {"mean": mean(values), "sample_sd": stdev(values)}
        if ds == "rwku":
            item["bypass_verification"] = {k: sum(r["bypass_verification"][k] for r in seeds)
                                           for k in seeds[0]["bypass_verification"]}
            item["neighbor_fires"] = {k: sum(r["neighbor_fires"][k] for r in seeds) for k in ("active", "total")}
        else:
            item["correct_edit_reference"] = {
                k: {"mean": mean(r["correct_edit_reference"][k] for r in seeds),
                    "sample_sd": stdev(r["correct_edit_reference"][k] for r in seeds)}
                for k in ("Eff", "Gen")}
            item["routes"] = {kind: {k: sum(r["routes"][kind][k] for r in seeds) for k in example}
                              for kind, example in seeds[0]["routes"].items()}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/native_relation_multiseed_v1"))
    parser.add_argument("--publish", type=Path, default=Path("results/native_relation_3b_five_seeds"))
    args = parser.parse_args()
    pending = []
    for ds in DATASETS:
        for seed in range(1, 6):
            run = args.root / ds / f"seed{seed}"
            folders = [run] if ds == "rwku" else [run, run / "paper_control"]
            pending.extend(folder for folder in folders if not (folder / f"official_{ds}_eval.json").is_file())
    if pending:
        raise SystemExit(f"Waiting for {len(pending)} official reports, including {pending[0]}")
    rows = [run_result(ds, seed, args.root, args.publish) for ds in DATASETS for seed in range(1, 6)]
    if len({r["model_revision"] for r in rows}) != 1:
        raise ValueError("The comparison mixes model revisions")
    reference = read(Path("results/native_relation_dictionary_seed1/live.json"))
    for row in rows:
        if row["seed"] == 1 and row["dataset"] in reference:
            frozen = reference[row["dataset"]]["native"]
            row["seed1_replication_delta"] = {k: row["dictionary"][k] - frozen[k] for k in METRICS}
            row["seed1_replication_delta"]["wrong_relation_fires"] = (
                row["routes"]["standard_wrong_relation"]["dictionary"] - frozen["wrong_relation_fires"])
    save(args.publish / "per_seed.json", rows)
    save(args.publish / "aggregate.json", {"seeds_1_to_5": summarize(rows),
                                          "seeds_2_to_5": summarize([r for r in rows if r["seed"] != 1])})


if __name__ == "__main__":
    main()
