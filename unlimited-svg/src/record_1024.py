"""1024px: record vision layer calls (global attention unmasked) on meta tensors, plan at ~100MiB per chunk."""
import json, torch
from common import load, Vision
from furyfast_split_v2 import record_layers, split_plan
from unmasked_attn import unmask_global_attention
tok, model = load()
v = Vision(model).eval().to("meta")
print("unmasked", unmask_global_attention(v.sam))
calls = record_layers(v, torch.empty(1, 3, 1024, 1024, dtype=torch.bfloat16, device="meta"))
json.dump(calls, open("layer_calls_1024.json", "w"))
plan = split_plan(calls, budget_bytes=100 << 20)
plan["model_transforms"] = json.load(open("split_plan_unmasked.json"))["model_transforms"]
json.dump(plan, open("split_plan_1024.json", "w"), indent=1)
ops = {}
for c in calls: ops[c["op"]] = ops.get(c["op"], 0) + 1
print(ops)
for r in plan["rules"]: print(r["op"], {k: x for k, x in r.items() if k.endswith("_shape")}, r["split"], r["why"])
