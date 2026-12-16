"""Pool the complete 3 x 5 array. Do not average ratios across seeds."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def pool(reports):
    totals = defaultdict(Counter)
    disagreements = Counter()
    for report in reports:
        disagreements.update(report["replay_disagreements"])
        for name, group in report["pooled"].items():
            row = totals[name]
            for key in ("n", "paper", "dictionary", "guard", "vetoes"):
                row[key] += group[key]
            if group["vetoes"]:
                row["top1_changes"] += group["vetoed_top1_changes"]
                row["tv_sum"] += group["vetoed_mean_next_token_tv"] * group["vetoes"]
    for row in totals.values():
        if row["vetoes"]:
            row["mean_tv"] = row.pop("tv_sum") / row["vetoes"]
    return {"groups": dict(totals), "disagreements": dict(disagreements)}


def collect(root):
    by_dataset = {}
    reports = []
    variants = set()
    for dataset in ("mcf", "zsre", "mquake"):
        batch = []
        for seed in range(1, 6):
            name = f"{dataset}/seed{seed}"
            path = root / (name + ".json")
            report = json.loads(path.read_text())
            variants.add(report.get("cloze", False))
            if len(variants) > 1:
                raise ValueError("Cannot pool different guard configurations")
            if (report["mode"] != "live" or list(report["runs"]) != [name]
                    or report["runs"][name] != report["pooled"]):
                raise ValueError(f"Mismatched result in {path}")
            batch.append(report)
        by_dataset[dataset] = pool(batch)
        reports.extend(batch)
    return {**by_dataset, "all": pool(reports)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory for one complete Slurm array")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    results = collect(args.root)
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
        return
    print("dataset group n paper dictionary guard vetoes top1_changes mean_tv")
    for dataset, result in results.items():
        print(dataset, "replay_disagreements", result["disagreements"])
        for group, row in sorted(result["groups"].items()):
            print(dataset, group, row["n"], row["paper"], row["dictionary"], row["guard"],
                  row["vetoes"], row.get("top1_changes", 0),
                  round(row["mean_tv"], 6) if row["vetoes"] else "-")


if __name__ == "__main__":
    main()
