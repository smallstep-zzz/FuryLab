"""Record LM layer calls (static NPU form) for FuryFast: prefill bucket and one decode step at a long KV.

MoE is recorded in its static form: every routed expert runs on every token and the gate weights
(zero for unchosen experts) combine them, so no data-dependent shapes remain.
usage: record_lm.py PREFILL_T CONTEXT
"""
import json
import sys

import torch

from common import load
from furyfast_split_v2 import record_layers, split_plan

T, L = int(sys.argv[1]), int(sys.argv[2])
tok, model = load()
lm = model.model
mod = sys.modules[type(lm.layers[1].mlp).__module__]
Base = mod.DeepseekV2Model


def dense_moe(self, h):
    shape = h.shape
    idx, w, _ = self.gate(h)
    x = h.view(-1, shape[-1])
    gate = torch.zeros(x.shape[0], len(self.experts), dtype=x.dtype, device=x.device).scatter(1, idx, w.to(x.dtype))
    y = sum(e(x) * gate[:, i:i + 1] for i, e in enumerate(self.experts))
    return y.view(shape) + self.shared_experts(h)


type(lm.layers[1].mlp).forward = dense_moe
# real CPU tensors: rotary embedding refuses meta under autocast
cfg = lm.config
hd = cfg.hidden_size // cfg.num_attention_heads


def run(t, past):
    x = torch.randn(1, t, cfg.hidden_size, dtype=torch.bfloat16, device="cpu")
    pkv = None
    if past:
        kv = lambda: torch.zeros(1, cfg.num_key_value_heads, past, hd, dtype=torch.bfloat16, device="cpu")
        pkv = tuple((kv(), kv()) for _ in range(cfg.num_hidden_layers))
    out = Base.forward(lm, inputs_embeds=x, past_key_values=pkv, use_cache=True, return_dict=True)
    model.lm_head(out.last_hidden_state[:, -1:])


seen = []
from furyfast_split_v2 import watch_layers
with watch_layers(seen), torch.no_grad():
    run(T, 0)
    n_prefill = len(seen)
    run(1, L - 1)
print("attention class", type(lm.layers[0].self_attn).__name__, "prefill calls", n_prefill, "decode calls", len(seen) - n_prefill)
json.dump(seen, open(f"layer_calls_lm_{T}_{L}.json", "w"))
plan = split_plan(seen, budget_bytes=100 << 20)
plan["model_transforms"] = ["moe: static dense form (all routed experts x gate weights)"]
json.dump(plan, open(f"split_plan_lm_{T}_{L}.json", "w"), indent=1)
ops = {}
for c in seen:
    ops[c["op"]] = ops.get(c["op"], 0) + 1
print(ops)
for r in plan["rules"]:
    print(r["op"], {k: x for k, x in r.items() if k.endswith("_shape")}, r["split"], r["why"])
