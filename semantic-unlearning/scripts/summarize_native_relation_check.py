"""Verify and package the two live dictionary evaluations against the paired seed-1 paper runs."""
import argparse
import gzip
import json
from pathlib import Path

from l16_paper_table import metrics, mquake_overlap, mquake_spe_no_overlap
from summarize_mcf_layer_sweep import collect
from summarize_relation_probe_transfer import official_routes, package, paired_cases


def read(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", type=Path, default=Path("results/native_relation_dictionary_seed1"))
    args = parser.parse_args()
    prior_dir = Path("results/relation_probe_transfer_seed1")
    prior = read(prior_dir / "comparison.json")
    replay = read(args.publish / "replay.json")
    result = {}
    for ds in ("zsre", "mquake"):
        spec = read(args.publish / f"{ds}_dictionary.json")
        facts = [dict(f, class_index=(0 if f["label"] is not None else -1)) for f in spec["facts"]]
        fit = read(Path(f"outputs/{ds}_multiseed_ours_v1/seed1/L19/router/linear_router_dataset.json"))
        wordings = {" ".join(r["prompt"].casefold().split()) for r in fit if r["kind"] == "positive" and r["split"] == "fit"}
        paper = read(prior_dir / ds / "paper_official.json.gz")
        paper_audit = read(prior_dir / ds / "wrong_relation_routes.json.gz")
        paired = paired_cases(ds, paper)
        overlap = mquake_overlap(Path("outputs/l16_ours_v1/mquake/seed1/genie")) if ds == "mquake" else None
        result[ds] = {
            arm: {**{k: prior[ds]["official"][arm][k] for k in ("Eff", "Gen", "Spe", "PPL")},
                  "wrong_relation_fires": prior[ds]["wrong_relation"][f"{arm}_fires"]}
            for arm in ("paper", "probe")}
        for arm, path, replay_key in (
            ("native", "outputs/native_relation_dictionary_v1", "dictionary_plus_classifier"),
            ("property_names", "outputs/native_relation_property_names_v1", "plus_property_names"),
        ):
            run = Path(path) / ds / "seed1"
            src = run / f"official_{ds}_eval.json"
            report = read(src)
            if report["seed"] != 1 or report.get("genie") or report.get("baseline") or paired_cases(ds, report) != paired:
                raise ValueError(f"Unpaired seed-1 evaluation: {run}")
            audit = read(run / "live_wrong_relation.json")
            if [{k: v for k, v in r.items() if k != "native_dictionary"} for r in audit] != paper_audit:
                raise ValueError(f"Wrong-relation controls differ in {run}")
            counters = (report.get("runtime_counters_total") or report["runtime_counters"])["native_relation_decisions_changed"]
            official = metrics(ds, collect(run, arm))
            if any(v is None for v in official.values()) or sum(counters.values()) == 0:
                raise ValueError(f"Missing live dictionary metrics/counters in {run}")
            dest = args.publish / ds / arm
            dest.mkdir(parents=True, exist_ok=True)
            measured = {
                **official, "correct_routes": official_routes(ds, report, facts, wordings),
                "wrong_relation_fires": sum(r["native_dictionary"] is not None for r in audit),
                "wrong_relation_prompts": len(audit), "previously_silent_controls_fired": sum(
                    r["native_dictionary"] is not None and r["paper"] is None for r in audit),
                "live_route_changes": counters, "ppl_active_rows": report["runtime_aligned_PPL_route_activity"]["active_batch_rows"],
                "sha256_uncompressed": {"official.json.gz": package(src, dest / "official.json.gz"),
                                        "wrong_relation.json.gz": package(run / "live_wrong_relation.json", dest / "wrong_relation.json.gz")},
            }
            if ds == "zsre":
                clear = [r for r in audit if (r["meta"]["case_id"], r["meta"]["question_from_case"])
                         not in {(12588, 5209), (16907, 9494)}]
                measured["reviewed_wrong_relation"] = [sum(r["native_dictionary"] is not None for r in clear), len(clear)]
            else:
                measured["Spe_nonoverlap"] = mquake_spe_no_overlap(run, overlap)
                clean = [r for r in audit if not r["in_mcf_probe_fit"] and not r["target_router_splits_seen"]]
                measured["previous_exact_text_disjoint_wrong_relation"] = [sum(r["native_dictionary"] is not None for r in clean), len(clean)]
            predicted = replay[ds][replay_key]
            measured["live_minus_replay"] = {k: official[k] - predicted[k] for k in ("Eff", "Gen")}
            measured["live_minus_replay"]["false_fires"] = measured["wrong_relation_fires"] - predicted["wrong_relation"]["fires"]
            result[ds][arm] = measured
    (args.publish / "live.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
