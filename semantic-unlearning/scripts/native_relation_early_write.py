"""Apply a frozen text relation dictionary to each distinct request-prefix decision."""
from early_write import EarlyWriteCausalLM
from native_relation_dictionary import Router


class NativeRelationEarlyWrite(EarlyWriteCausalLM):
    def __init__(self, base_model, artifact, write_layer, write_mode):
        spec = artifact["native_relation_dictionary"]
        if [f["id"] for f in spec["facts"]] != [f["id"] for f in artifact["facts"]]:
            raise ValueError("Relation dictionary uses a different fact order")
        super().__init__(base_model, artifact, write_layer, write_mode)
        self.relation_reader = Router(spec["facts"], spec["templates"], spec["classifier"], spec.get("property_names"))
        self.contrast_guard = None
        if spec.get("contrast_guard") is not None:
            from relation_contrasts import ContrastGuard
            self.contrast_guard = ContrastGuard(spec["facts"], spec["templates"], spec["contrast_guard"])
        self.changed_routes = {"veto": 0, "rescue": 0, "switch": 0}

    def _route(self, input_ids, attention_mask, boundaries):
        if self.oracle is not None:
            return super()._route(input_ids, attention_mask, boundaries)
        ids = input_ids.detach().cpu().tolist()
        masks = None if attention_mask is None else attention_mask.detach().cpu().tolist()
        keys = [tuple(t for _, t in self._prompt(row, None if masks is None else masks[i], boundaries[i]))
                for i, row in enumerate(ids)]
        fresh = list(dict.fromkeys(k for k in keys if k not in self.route_cache))
        if fresh:
            try:
                super()._route(input_ids, attention_mask, boundaries)
                prompts = self.bank.ensure_tokenizer().batch_decode(
                    fresh, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                updates = {k: self.relation_reader.decide(text, self.route_cache[k], learned=True)
                           for k, text in zip(fresh, prompts, strict=True)}
                if self.contrast_guard is not None:
                    updates = {k: self.contrast_guard.apply(text, updates[k])
                               for k, text in zip(fresh, prompts, strict=True)}
            except Exception:
                for k in fresh:
                    self.route_cache.pop(k, None)
                raise
            for k, final in updates.items():
                prior = self.route_cache[k]
                if prior != final:
                    action = "veto" if final < 0 else "rescue" if prior < 0 else "switch"
                    self.changed_routes[action] += 1
            self.route_cache.update(updates)
        return [self.route_cache[k] for k in keys]

    def counters(self):
        return {**super().counters(), "native_relation_decisions_changed": dict(self.changed_routes)}
