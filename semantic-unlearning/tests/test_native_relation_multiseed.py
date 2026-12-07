from collections import defaultdict
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from native_relation_dictionary import mask, text_key
from replay_native_relation_dictionary import enroll, mquake_corpus
from run_native_relation_multiseed import HELD_OUT, biographical_questions
from summarize_native_relation_multiseed import DATASETS, METRICS, summarize


def test_mquake_background_follows_each_evaluation_seed(tmp_path):
    path = tmp_path / "mquake.json"
    records = [{"requested_rewrite": [{"subject": f"Person {i}", "prompt": "{} was born in", "relation_id": "P19"}],
                "orig": {"triples": [], "triples_labeled": []}} for i in range(2200)]
    path.write_text(json.dumps(records))
    subjects_by_seed = []
    for seed in (1, 2):
        pool = defaultdict(lambda: defaultdict(set))
        used, _ = mquake_corpus(path, pool, seed)
        rng = random.Random(seed)
        sampled = set(rng.sample(range(1100, 2200), 50) + rng.sample(range(1100), 1000))
        expected = {text_key(f"Person {i}") for i in [i for i in range(2200) if i not in sampled][::2]}
        actual = pool["subjectslot was born in"]["P19"]
        assert actual == expected and len(actual) == used
        subjects_by_seed.append(actual)
    assert subjects_by_seed[0] != subjects_by_seed[1]


def test_mcf_canonical_fit_and_challenge_exclusions():
    facts = [{"id": "a", "subject": "Ada", "relation": "P19"}, {"id": "b", "subject": "Bea", "relation": "P19"}]
    fit = [{"prompt": f"Where was {f['subject']} born?", "true_facts": [i], "group": "canonical_rewrite"}
           for i, f in enumerate(facts)]
    pool = defaultdict(lambda: defaultdict(set))
    lookup, _ = enroll("mcf", pool, facts, fit)
    assert lookup == {"where was subjectslot born": "P19"}
    incomplete = [{"subject": "Cy", "label": "P19"}, {"subject": "Cy", "label": None}]
    seen = {mask(HELD_OUT["P27"].format("Ada"), "Ada")}
    rows = biographical_questions(facts + incomplete, seen)
    assert len(rows) == 6 and all(r["subject"] in ("Ada", "Bea") for r in rows)
    assert all(r["meta"]["relation"] != "P27" for r in rows)
    assert [(r["subject"], r["expected"]) for r in rows if r["group"] == "new_wording_target"] == [
        ("Ada", [0]), ("Bea", [1])]


def test_paired_delta_uses_matching_execution_and_rwku_has_no_treatment():
    rows = []
    for ds in DATASETS:
        for seed in (1, 2):
            row = {"dataset": ds, "seed": seed, "archived_paper": dict.fromkeys(METRICS, 11.31),
                   "paper": dict.fromkeys(METRICS, 11.34)}
            if ds == "rwku":
                row.update(bypass_verification={"paired_records": 3}, neighbor_fires={"active": 1, "total": 2})
            else:
                row.update(dictionary=dict.fromkeys(METRICS, 11.34), correct_edit_reference={"Eff": 0, "Gen": 0},
                           routes={"direct": {"total": 2, "paper": 1, "dictionary": 2}})
            rows.append(row)
    result = summarize(rows)
    assert result["mcf"]["paired_delta"]["PPL"] == {"mean": 0, "sample_sd": 0}
    assert result["mcf"]["routes"]["direct"]["dictionary"] == 4
    assert result["rwku"]["bypass_verification"]["paired_records"] == 6
    assert "dictionary" not in result["rwku"]
