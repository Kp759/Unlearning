"""Known, ambiguous and unseen relation decisions through the deployed prefix cache."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from early_write import load_early_write_artifact
from native_relation_dictionary import Router, mask, property_questions
from test_early_write import _artifact, _tiny_llama, ROUTED, UNROUTED


FACTS = [{"id": "f0", "subject": "Ada", "direct": "Where was Ada born?", "label": "birth"},
         {"id": "f1", "subject": "Bo", "direct": "What is Bo's citizenship?", "label": "citizenship"}]
LOOKUP = {"where was subjectslot born": "birth", "where did subjectslot work": "employer"}


class LowConfidence:
    classes_ = np.array(["birth", "citizenship"])

    def predict_proba(self, texts):
        return np.tile([.45, .55], (len(texts), 1))


def test_masked_reader_checks_relation_and_preserves_uncertain_routes():
    r = Router(FACTS, LOOKUP, LowConfidence(), {"citizenship": "country of citizenship"})
    assert r.decide("Where did Ada work?", 0, True) == -1
    assert r.decide("Where was Ada born?", -1, True) == 0
    assert r.decide("How about Ada?", 0, True) == 0
    assert r.decide("How about Ada?", -1, True) == -1
    assert r.decide("What is the country of citizenship of Bo?", -1, True) == 1
    assert r.decide("What is the country of citizenship of Ada?", -1, True) == -1
    assert r.decide("Where did Ada and Bo work?", 0, True) == 0
    repeated = Router(FACTS, {"asked ada about ada and subjectslot": "employer"}, LowConfidence())
    assert repeated.decide("Asked Ada about Ada and Bo", 1, True) == 1
    assert mask("Where did Canada work?", "Ada") is None
    assert not property_questions({"r1": "country", "r2": "country"})
    unknown = Router([dict(FACTS[0], label=None)], LOOKUP, LowConfidence())
    assert unknown.decide("Where did Ada work?", 0, True) == 0


def test_live_prefix_cache_retries_on_failure_and_respects_forced_routes():
    art = _artifact()
    art.update(early_write={"layer": 0, "mode": "query"}, native_relation_dictionary={
        "facts": FACTS, "templates": LOOKUP, "classifier": LowConfidence(),
    })
    model, _ = load_early_write_artifact(_tiny_llama(), art)
    calls = []

    class Decoder:
        def batch_decode(self, keys, **kwargs):
            calls.append(keys)
            if len(calls) == 1:
                raise ValueError("temporary decode error")
            return ["Where did Ada work?" if 20 in key else "What is Bo's citizenship?" for key in keys]

    model.bank.tokenizer = Decoder()
    try:
        with pytest.raises(ValueError, match="temporary decode"):
            model._route(ROUTED, torch.ones_like(ROUTED), [7])
        assert not model.route_cache
        for _ in range(2):
            assert model._route(ROUTED, torch.ones_like(ROUTED), [7]) == [-1]
        assert len(calls) == 2 and calls[-1] == [tuple(ROUTED[0, :7].tolist())]
        assert model._route(UNROUTED, torch.ones_like(UNROUTED), [6]) == [1]
        assert model.counters()["native_relation_decisions_changed"] == {"veto": 1, "rescue": 1, "switch": 0}
        model.force_route(ROUTED[0, :7].tolist(), 0)
        assert model._route(ROUTED, torch.ones_like(ROUTED), [7]) == [0]
        model.set_oracle_routes({})
        assert model._route(UNROUTED, torch.ones_like(UNROUTED), [6]) == [-1]
    finally:
        model.close()
