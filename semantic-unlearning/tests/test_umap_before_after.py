"""Before/after capture on the verified UMAP prompts (scripts/umap_before_after.py), tiny model."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

pytest.importorskip("transformers")

from early_write import EarlyWriteCausalLM  # noqa: E402
from test_early_write import HIDDEN, ROUTED, UNROUTED, _artifact, _tiny_llama  # noqa: E402
from umap_before_after import capture_points, live_route  # noqa: E402


class _Tok:
    eos_token_id = 2

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [40, 41]}

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(i) for i in ids)


def _wrapper(write_layer=1):
    base = _tiny_llama()
    rows = torch.zeros(2, HIDDEN)
    rows[0] = 4.0
    return base, EarlyWriteCausalLM(base, _artifact(router_layer=2), write_layer=write_layer,
                                    write_mode="query", rows=rows)


def test_before_is_exact_base_and_only_the_routed_prompt_moves_from_the_write_block():
    base, ew = _wrapper(write_layer=1)
    prompts = [ROUTED[0].tolist(), UNROUTED[0].tolist()]
    routes = [live_route(ew, ids) for ids in prompts]
    assert routes == [0, -1]
    before, after, records = capture_points(ew, _Tok(), prompts, routes, ["x", None], gen_tokens=3)
    assert before.shape == (3, 2, HIDDEN)
    ew.close()                                 # the plain base model, no SURE hooks
    store = []
    handles = [b.register_forward_hook(lambda m, a, o: store.append((o[0] if isinstance(o, tuple) else o)[0, -1]))
               for b in base.model.layers]
    with torch.no_grad():
        base(input_ids=ROUTED)
    for h in handles:
        h.remove()
    assert torch.equal(before[:, 0], torch.stack(store).float())
    # routed prompt: identical before the write block, changed from it on
    assert torch.equal(before[0, 0], after[0, 0])
    assert not torch.equal(before[1, 0], after[1, 0])
    assert not torch.equal(before[2, 0], after[2, 0])
    # unrouted prompt: never changes
    assert torch.equal(before[:, 1], after[:, 1])
    assert records[1]["next_token_kl_before_after"] == 0.0
    assert records[0]["answer_first_prob_before"] != records[0]["answer_first_prob_after"]
    assert records[0]["state_max_abs_diff_per_block"][0] == 0.0
    assert records[0]["greedy_before"] and records[0]["greedy_after"] is not None
    # the cache is left holding the live decision
    assert ew.route_cache[tuple(prompts[0])] == 0
