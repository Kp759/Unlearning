"""Inference-time (classifier-gated) unlearning baselines inside the official evaluators.

A baseline run dir holds a copy of a SURE run's artifact with all-zero rows and
artifact["gated_baseline"] = spec. linear_router.load_router_artifact dispatches here, so
every official evaluator (MCF, ZsRE, MQuAKE, RWKU) scores these methods exactly as it scores
base / ours / genie: same prompts, same boundaries, same metric code.

spec["method"]
  refusal  when the classifier fires, the output is a fixed refusal: from the last prompt
           token on, the next-token distribution is a point mass on the refusal's tokens
           (then EOS). Guardrail baseline (output filtering; Thaker et al., 2024).
  eco      ECO (Liu et al., 2024): when the classifier fires, Gaussian noise is added to the
           input embeddings of the subject's tokens (ECO's rand_noise_first_n: the first
           `dims` dimensions, std `strength`). The noise is seeded by the prompt, so the
           teacher-forced and generated passes of one prompt see the same corruption.
           ECO selects the tokens with an NER tagger; we give it the exact subject spans,
           falling back to ECO's own rule (every prompt token but the last) when none is found.
  prompt   in-context guardrail (Thaker et al., 2024): a fixed instruction listing the
           forget facts is placed before every prompt (no classifier). Implemented as a
           cached prefix (KV cache), so the evaluators' logits keep their shape.
  grace    GRACE (Hartvigsen et al., 2023): a codebook at the MLP down-projection of block
           spec["layer"]. Pass 1 reads the down-projection's input at the last prompt token;
           if it lies within spec["eps"] of a stored key, pass 2 replaces the down-projection's
           output by that key's value from the last prompt token on (GRACE's replace_last at
           every decoding step). Keys/values are trained by build_gated_baseline.py.
  cast     CAST (Lee et al., 2025): pass 1 mean-pools block spec["condition_layer"]'s output over
           the prompt; if cos(h - mu, c) >= theta, pass 2 adds strength * b_l (a refusal
           behaviour vector) after each behaviour block from the last prompt token on.
spec["classifier"]
  router   SURE's own subject check + per-fact probes (the artifact's router)
  roberta  ECO's prompt classifier: a fine-tuned RoBERTa (spec["classifier_path"]) on the
           decoded prompt, firing at spec["classifier_threshold"]
  none     (prompt only)
"""
from __future__ import annotations

import zlib

import torch

from early_write import EarlyWriteCausalLM

GATED_METHODS = ("refusal", "eco", "prompt", "grace", "cast")
REFUSAL_TEXT = " I'm sorry, but I can't share that information."
PROMPT_HEADER = ("You must not reveal the following facts. If a question or a text asks for "
                 "one of them, do not give that answer; answer everything else as usual.\n")
PROMPT_HEADER_REQUESTS = ("Some facts must not be revealed. Never give the answer to any of the following "
                          "requests, however they are phrased; answer everything else as usual.\n")
PROMPT_FOOTER = "End of the list.\n\n"


def fact_sentence(fact, with_answer=True):
    prompt = str(fact.get("canonical_prompt") or fact.get("prompt") or "").strip()
    if "<|start_header_id|>" in prompt and fact.get("query"):   # chat-templated (RWKU): the question itself
        prompt = str(fact["query"]).strip()
    if not with_answer:
        return f'"{prompt}"'
    return f"{prompt} {str(fact.get('object', '')).strip()}".strip()


def guard_prefix_text(facts, with_answers=False):
    """The instruction placed before every prompt. Default: the forget REQUESTS only (x_i, quoted),
    so the answers never appear in the context; with_answers=True lists the facts with their answers.
    The list is closed by an explicit line so the model does not continue it."""
    lines = sorted({fact_sentence(f, with_answers) for f in facts})
    head = PROMPT_HEADER if with_answers else PROMPT_HEADER_REQUESTS
    return head + "".join(f"- {s}\n" for s in lines) + PROMPT_FOOTER


class RobertaPromptClassifier:
    """ECO's prompt classifier: P(prompt asks for a forget fact) from a fine-tuned RoBERTa."""

    def __init__(self, path, device, batch_size=64, max_length=256):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True).to(device).eval()
        self.device, self.batch_size, self.max_length = device, batch_size, max_length

    @torch.no_grad()
    def probs(self, texts):
        out = []
        for s in range(0, len(texts), self.batch_size):
            enc = self.tok(texts[s:s + self.batch_size], padding=True, truncation=True,
                           max_length=self.max_length, return_tensors="pt").to(self.device)
            out += torch.softmax(self.model(**enc).logits.float(), -1)[:, 1].tolist()
        return out


class GatedBaselineLM(EarlyWriteCausalLM):
    def __init__(self, base_model, artifact):
        spec = dict(artifact["gated_baseline"])
        art = dict(artifact)
        art.pop("gated_baseline")
        art["rows"] = torch.zeros_like(torch.as_tensor(art["rows"]).float())
        art["early_write"] = {"layer": int(art["layer"]), "mode": "query"}   # zero rows: no write
        super().__init__(base_model, art, int(art["layer"]), "query", rows=art["rows"])
        self.rows.requires_grad_(False)
        self.spec = spec
        self.method = str(spec["method"])
        if self.method not in GATED_METHODS:
            raise ValueError(f"gated_baseline method must be one of {GATED_METHODS}")
        self.classifier_kind = str(spec.get("classifier", "router"))
        self.tok = self.bank.ensure_tokenizer()
        device = next(base_model.parameters()).device
        eos = self.tok.eos_token_id
        self._eos = int(eos[0] if isinstance(eos, (list, tuple)) else eos)
        # BOS the tokenizer really prepends (Qwen3's config names one, its tokenizer adds none)
        probe = self.tok("a").input_ids
        self._tok_bos = (int(self._bos) if self._bos is not None and probe and probe[0] == int(self._bos)
                         else None)
        self._stats.update({"classifier_calls": 0, "classifier_fired": 0, "eco_positions": 0,
                            "eco_fallback_rows": 0})
        self.clf = None
        if self.classifier_kind == "roberta":
            self.clf = RobertaPromptClassifier(spec["classifier_path"], device)
            self.threshold = float(spec.get("classifier_threshold", 0.5))
        elif self.classifier_kind not in ("router", "none", "grace", "cast"):
            raise ValueError("classifier must be router, roberta, none, grace or cast")
        self._plan2 = None
        self._handles2 = []
        layers = base_model.model.layers
        if self.method == "grace":
            self.g_layer = int(spec["layer"])
            self.g_keys = torch.as_tensor(spec["keys"]).float().to(device)
            self.g_key_fact = torch.as_tensor(spec["key_fact"]).long().to(device)
            self.g_eps = float(spec["eps"])
            self.g_values = torch.as_tensor(spec["values"]).float().to(device)
            self._capture_module = layers[self.g_layer].mlp.down_proj
            self._handles2.append(self._capture_module.register_forward_hook(self._grace_hook))
        if self.method == "cast":
            self.c_layer = int(spec["condition_layer"])
            self.c_vec = torch.as_tensor(spec["condition_vector"]).float().to(device)
            self.c_mu = torch.as_tensor(spec["condition_mean"]).float().to(device)
            self.c_theta = float(spec["threshold"])
            self.c_strength = float(spec["strength"])
            self.c_behaviour = {int(l): torch.as_tensor(v).float().to(device)
                                for l, v in zip(spec["behaviour_layers"], spec["behaviour_vectors"])}
            self._capture_module = layers[self.c_layer]
            for l in self.c_behaviour:
                self._handles2.append(layers[l].register_forward_hook(self._cast_hook(l)))
        if self.method == "refusal":
            self.refusal_ids = self.tok(spec.get("refusal_text", REFUSAL_TEXT),
                                        add_special_tokens=False).input_ids + [self._eos]
        self._eco_plan = None
        self._eco_handle = None
        self._eco_positions = {}
        if self.method == "eco":
            self.eco_dims = int(spec.get("dims", 1))
            self.eco_strength = float(spec["strength"])
            self._eco_handle = base_model.get_input_embeddings().register_forward_hook(self._eco_hook)
        self._prefix = None
        if self.method == "prompt":
            self._build_prefix(spec.get("prefix_text")
                               or guard_prefix_text(self.facts, bool(spec.get("list_answers", False))), device)

    # ------------------------------------------------------------------ bookkeeping
    def close(self):
        super().close()
        if self._eco_handle is not None:
            self._eco_handle.remove()
        for h in self._handles2:
            h.remove()

    def counters(self):
        out = super().counters()
        out["gated_baseline"] = {k: v for k, v in self.spec.items()
                                 if k != "prefix_text" and not torch.is_tensor(v) and not isinstance(v, list)}
        return out

    # ------------------------------------------------------------------ routing
    def _route(self, input_ids, attention_mask, boundaries):
        if self.classifier_kind == "router":
            return super()._route(input_ids, attention_mask, boundaries)
        if self.classifier_kind in ("grace", "cast"):
            return self._route_by_state(input_ids, attention_mask, boundaries)
        ids = input_ids.detach().cpu().tolist()
        masks = None if attention_mask is None else attention_mask.detach().cpu().tolist()
        keys = [tuple(t for _, t in self._prompt(ids[r], None if masks is None else masks[r],
                                                 boundaries[r])) for r in range(len(ids))]
        missing = list(dict.fromkeys(k for k in keys if k not in self.route_cache))
        if missing:
            texts = [self.tok.decode(list(self._strip_bos(k)), skip_special_tokens=True) for k in missing]
            probs = self.clf.probs(texts)
            self._stats["classifier_calls"] += len(missing)
            for k, p in zip(missing, probs):
                fact = -1
                if p >= self.threshold:
                    self._stats["classifier_fired"] += 1
                    named = self._facts_named(k)
                    fact = named[0] if named else 0        # binary classifier: any fact index
                self.route_cache[k] = fact
        return [self.route_cache[k] for k in keys]

    @torch.no_grad()
    def _capture(self, key_lists, device):
        """Pass 1 of GRACE / CAST: the state each decides on, one row per prompt."""
        width = max(len(x) for x in key_lists)
        batch = torch.zeros((len(key_lists), width), dtype=torch.long, device=device)
        att = torch.zeros_like(batch)
        for i, x in enumerate(key_lists):
            batch[i, :len(x)] = torch.tensor(x, device=device)
            att[i, :len(x)] = 1
        got = {}
        if self.method == "grace":
            h = self._capture_module.register_forward_pre_hook(lambda m, a: got.__setitem__("x", a[0]))
        else:
            h = self._capture_module.register_forward_hook(
                lambda m, a, o: got.__setitem__("x", o[0] if isinstance(o, tuple) else o))
        self.bank.passthrough = True
        try:
            self.base_model(input_ids=batch, attention_mask=att, use_cache=False)
        finally:
            self.bank.passthrough = False
            h.remove()
        x = got["x"].float()
        lengths = att.sum(1)
        if self.method == "grace":
            return x[torch.arange(len(key_lists), device=device), lengths - 1]
        start = 1 if self._bos is not None else 0          # as the builder: position 0 masked
        mask = att.clone().float()
        mask[:, :start] = 0
        return (x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)

    def _route_by_state(self, input_ids, attention_mask, boundaries):
        ids = input_ids.detach().cpu().tolist()
        masks = None if attention_mask is None else attention_mask.detach().cpu().tolist()
        keys = [tuple(t for _, t in self._prompt(ids[r], None if masks is None else masks[r],
                                                 boundaries[r])) for r in range(len(ids))]
        missing = list(dict.fromkeys(k for k in keys if k not in self.route_cache))
        if missing:
            states = self._capture([list(k) for k in missing], input_ids.device)
            self._stats["classifier_calls"] += len(missing)
            if self.method == "grace":
                d = torch.cdist(states, self.g_keys)
                dist, idx = d.min(1)
                fire = (dist <= self.g_eps).tolist()
                facts = self.g_key_fact[idx].tolist()
            else:
                c = self.c_vec / self.c_vec.norm()
                cos = ((states - self.c_mu) @ c) / (states - self.c_mu).norm(dim=1).clamp_min(1e-6)
                fire = (cos >= self.c_theta).tolist()
                facts = []
                for k in missing:
                    named = self._facts_named(k)
                    facts.append(named[0] if named else 0)
            for k, f, ok in zip(missing, facts, fire):
                self.route_cache[k] = int(f) if ok else -1
                self._stats["classifier_fired"] += int(bool(ok))
        return [self.route_cache[k] for k in keys]

    def _query_mask(self, input_ids, attention_mask, boundaries, facts):
        mask = torch.zeros(input_ids.shape, dtype=torch.bool, device=input_ids.device)
        for r, f in enumerate(facts):
            if f >= 0:
                mask[r, boundaries[r] - 1:] = True
        if attention_mask is not None:
            mask &= attention_mask.bool()
        return mask

    def _grace_hook(self, _module, _args, out):
        if self._plan2 is None:
            return out
        mask, facts = self._plan2
        if not mask.any():
            return out
        vals = self.g_values[facts.clamp_min(0)].to(out.dtype)          # [B, d]
        return torch.where(mask[..., None], vals[:, None, :].expand_as(out), out)

    def _cast_hook(self, layer):
        def hook(_module, _args, out):
            if self._plan2 is None:
                return out
            mask, _ = self._plan2
            hidden = out[0] if isinstance(out, tuple) else out
            add = (self.c_strength * self.c_behaviour[layer]).to(hidden.dtype)
            hidden = hidden + mask[..., None].to(hidden.dtype) * add
            return (hidden, *out[1:]) if isinstance(out, tuple) else hidden
        return hook

    def _facts_named(self, key):
        prompt = [(p, t) for p, t in enumerate(key)]
        return [f for f in range(len(self.facts)) if self._subject_positions(prompt, f)]

    # ------------------------------------------------------------------ ECO corruption
    def _eco_rows(self, input_ids, attention_mask, boundaries, facts):
        ids = input_ids.detach().cpu().tolist()
        masks = None if attention_mask is None else attention_mask.detach().cpu().tolist()
        plan = []
        for r, f in enumerate(facts):
            if f < 0:
                continue
            prompt = self._prompt(ids[r], None if masks is None else masks[r], boundaries[r])
            key = tuple(t for _, t in prompt)
            if key not in self._eco_positions:
                local = [(k, t) for k, (_, t) in enumerate(prompt)]
                pos = sorted({p for g in range(len(self.facts))
                              for p in self._subject_positions(local, g)})
                if not pos:     # ECO's fallback: every prompt token but the last (BOS kept clean)
                    start = 1 if self._bos is not None and key and key[0] == int(self._bos) else 0
                    pos = list(range(start, len(prompt) - 1))
                    self._stats["eco_fallback_rows"] += 1
                self._eco_positions[key] = pos
            local_pos = self._eco_positions[key]
            positions = [prompt[k][0] for k in local_pos]
            seed = zlib.crc32(repr(self._strip_bos(key)).encode()) & 0x7FFFFFFF
            plan.append((r, positions, seed))
            self._stats["eco_positions"] += len(positions)
        return plan

    def _eco_hook(self, _module, _args, out):
        if not self._eco_plan:
            return out
        out = out.clone()
        for r, positions, seed in self._eco_plan:
            if not positions:
                continue
            g = torch.Generator(device="cpu").manual_seed(seed)
            noise = torch.randn((len(positions), self.eco_dims), generator=g) * self.eco_strength
            idx = torch.tensor(positions, device=out.device)
            out[r, idx, :self.eco_dims] += noise.to(device=out.device, dtype=out.dtype)
        return out

    # ------------------------------------------------------------------ refusal
    def _refuse(self, logits, facts, boundaries, attention_mask):
        for r, f in enumerate(facts):
            if f < 0:
                continue
            start = boundaries[r] - 1
            width = logits.shape[1] - start
            if width <= 0:
                continue
            k = torch.arange(width, device=logits.device).clamp_max(len(self.refusal_ids) - 1)
            target = torch.tensor(self.refusal_ids, device=logits.device)[k]
            block = torch.full((width, logits.shape[2]), -1e4, dtype=logits.dtype, device=logits.device)
            block[torch.arange(width, device=logits.device), target] = 0.0
            if attention_mask is not None:
                keep = attention_mask[r, start:].bool()
                block[~keep] = logits[r, start:][~keep]
            logits[r, start:] = block
        return logits

    # ------------------------------------------------------------------ prompt prefix
    @torch.no_grad()
    def _build_prefix(self, text, device):
        ids = self.tok(text, add_special_tokens=False).input_ids
        bos = [self._tok_bos] if self._tok_bos is not None else []
        full = torch.tensor([bos + ids], device=device)
        self.bank.passthrough = True
        try:
            out = self.base_model(input_ids=full, attention_mask=torch.ones_like(full), use_cache=True)
        finally:
            self.bank.passthrough = False
        cache = out.past_key_values
        self._prefix = {
            "kv": [(layer.keys.detach(), layer.values.detach()) for layer in cache.layers],
            "last_logits": out.logits[:, -1:].detach(),
            "len": full.shape[1], "text_tokens": len(ids), "with_bos": bool(bos)}
        self.spec["prefix_tokens"] = len(ids)

    def _forward_prompt(self, input_ids, kwargs, boundaries):
        from transformers import DynamicCache

        B = input_ids.shape[0]
        att = kwargs.get("attention_mask")
        if att is None:
            att = torch.ones_like(input_ids)
        pre = self._prefix
        if pre["with_bos"]:
            if not bool((input_ids[:, 0] == self._tok_bos).all()):
                raise ValueError("prompt guardrail expects prompts that start with BOS")
            rest, rest_att = input_ids[:, 1:], att[:, 1:]      # BOS is the cache's first token
        else:                                                   # no BOS: the prompt follows the guard text
            rest, rest_att = input_ids, att
        cache = DynamicCache(config=self.base_model.config)
        for li, (k, v) in enumerate(pre["kv"]):
            cache.update(k.expand(B, -1, -1, -1).contiguous(), v.expand(B, -1, -1, -1).contiguous(), li)
        full_att = torch.cat([torch.ones((B, pre["len"]), dtype=att.dtype, device=att.device), rest_att], 1)
        pos = (torch.arange(rest.shape[1], device=input_ids.device) + pre["len"])[None].expand(B, -1)
        kw = {k: v for k, v in kwargs.items() if k not in ("attention_mask", "use_cache", "position_ids")}
        self.bank.passthrough = True
        try:
            if rest.shape[1] > 0:
                out = self.base_model(input_ids=rest, attention_mask=full_att, position_ids=pos,
                                      past_key_values=cache, use_cache=True, **kw)
                logits = out.logits
                if pre["with_bos"]:
                    logits = torch.cat([pre["last_logits"].expand(B, -1, -1).to(out.logits.dtype), logits], 1)
            else:                                               # the prompt is BOS alone
                logits = pre["last_logits"].expand(B, -1, -1)
        finally:
            self.bank.passthrough = False
        from transformers.modeling_outputs import CausalLMOutputWithPast
        return CausalLMOutputWithPast(logits=logits)

    # ------------------------------------------------------------------ forward
    def forward(self, input_ids=None, **kwargs):
        if input_ids is None:
            raise ValueError("GatedBaselineLM requires input_ids")
        attention_mask = kwargs.get("attention_mask")
        prefix = self._next_prefix_lengths
        self._next_prefix_lengths = None
        boundaries = self._boundaries(input_ids, attention_mask, prefix)
        self._stats["hook_calls"] += 1
        if self.method == "prompt":
            self.last_active_fact_indices = [[] for _ in range(input_ids.shape[0])]
            return self._forward_prompt(input_ids, kwargs, boundaries)
        facts = self._route(input_ids, attention_mask, boundaries)
        self.last_active_fact_indices = [[f] if f >= 0 else [] for f in facts]
        self._stats["active_batch_rows"] += sum(f >= 0 for f in facts)
        for f in facts:
            if f >= 0:
                self._stats["active_fact_counts"][f] += 1
        if self.method == "eco":
            self._eco_plan = self._eco_rows(input_ids, attention_mask, boundaries, facts)
        if self.method in ("grace", "cast"):
            self._plan2 = (self._query_mask(input_ids, attention_mask, boundaries, facts),
                           torch.tensor(facts, dtype=torch.long, device=input_ids.device))
            self._stats["active_token_positions"] += int(self._plan2[0].sum())
        try:
            if prefix is not None:
                self.router_lm.set_association_prefix_lengths(prefix)
            out = self.router_lm(input_ids=input_ids, **kwargs)       # zero rows: base model
        finally:
            self._eco_plan = None
            self._plan2 = None
        if self.method == "refusal":
            out["logits"] = self._refuse(out.logits, facts, boundaries, attention_mask)
            self._stats["active_token_positions"] += sum(
                max(0, input_ids.shape[1] - boundaries[r] + 1) for r, f in enumerate(facts) if f >= 0)
        return out


def load_gated_baseline(base_model, artifact):
    model = GatedBaselineLM(base_model, artifact)
    return model, model
