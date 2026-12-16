"""Audit forced candidate labels on independent questions, excluding training matches."""
import argparse
from collections import Counter
import json
from pathlib import Path

from native_relation_dictionary import mask
from relation_contrasts import ContrastGuard, fit_guard, training_rows

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "results/relation_contrasts/diagnostic_questions.json"
SUBJECT = "River Smith"


def audit(rows):
    training = training_rows()
    guard = fit_guard()
    labels = sorted({row["label"] for row in rows})
    candidates = {
        pid: ContrastGuard([dict(subject=SUBJECT, direct="River Smith example", label=pid)], {}, guard)
        for pid in labels
    }
    by_label = {pid: Counter(raw=0, excluded=0, correct=0, correct_kept=0,
                             incorrect=0, incorrect_blocked=0) for pid in labels}
    for row in rows:
        label = row["label"]
        counts = by_label[label]
        counts["raw"] += 1
        text = row["template"].format(subject=SUBJECT)
        key = mask(text, SUBJECT)
        if not key:
            raise ValueError(f"Expected exactly one subject in {text!r}")
        if key in training:
            counts["excluded"] += 1
            continue
        for pid, candidate in candidates.items():
            route = candidate.apply(text, 0)
            if pid == label:
                counts["correct"] += 1
                counts["correct_kept"] += route == 0
            else:
                counts["incorrect"] += 1
                counts["incorrect_blocked"] += route == -1
    pooled = Counter()
    for counts in by_label.values():
        pooled.update(counts)
    return {"by_label": by_label, "pooled": pooled}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    args = parser.parse_args()
    print(json.dumps(audit(json.loads(args.questions.read_text(encoding="utf-8"))), indent=2))


if __name__ == "__main__":
    main()
