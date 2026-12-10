"""Compile the static LM graph whole (decode or prefill) as one unit: 100GiB, 12 threads, fresh process.
usage: build_lm.py decode|prefill OUTDIR LMAX T [layers per unit, e.g. 6,6]"""
import json
import os
import re
import sys
import time
from pathlib import Path

import torch
from common import load
from lm_static import Weights, Prefill, Decode, Host
from tplmachine.coarse_export import capture_stage, write_porting_settings
from tplmachine.coarse_adaptive import run_adaptive
from tplmachine.coarse_build import default_memory_limit

which, out, LMAX, T = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
out.mkdir(parents=True, exist_ok=False)
tok, model = load()
w = Weights(model).eval()
host = Host(model, LMAX)
del model
g = torch.Generator().manual_seed(0)
rnd = lambda *s: (torch.randn(*s, generator=g) * 0.5).to(torch.bfloat16)


def case(seed_kv):
    if which == "decode":
        kv = host.kv() if not seed_kv else [rnd(*host.shape) for _ in range(2 * host.n)]
        x, cos, sin, mask, pos = host.decode_inputs(0, 300 + 17 * seed_kv)
        return (rnd(1, x.shape[1]), cos, sin, mask, pos, *kv)
    return host.prefill_inputs(rnd(273 + 9 * seed_kv, host.emb.shape[1]), T)


unit = (Decode(w) if which == "decode" else Prefill(w)).eval()
cases = {"a": case(0), "b": case(1)}
t = time.time()
capture_stage(unit, cases, out/"captured", fold_constants=True)
print("captured", f"{time.time() - t:.0f}s", flush=True)
exported = torch.export.load(out/"captured"/"stage.pt2")
nodes = [dict(name=n.name, modules=[str(i[0]) for i in n.meta.get("nn_module_stack", {}).values()])
         for n in exported.module().graph.nodes if n.op in ("call_function", "call_method")]
del exported
sizes = [int(k) for k in (sys.argv[5] if len(sys.argv) > 5 else str(w.n)).split(",")]
assert sum(sizes) == w.n, sizes
unit_of = [u for u, k in enumerate(sizes) for _ in range(k)]
regions, cur = [[] for _ in sizes], 0
for n in nodes:
    ls = [int(m.group(1)) for s in n["modules"] for m in [re.search(r"layers\.(\d+)", s)] if m]
    cur = max(cur, unit_of[ls[-1]]) if ls else cur   # outside layers (head): stays with the unit before
    regions[cur].append(n["name"])
assert all(regions), [len(r) for r in regions]
print("nodes", len(nodes), "regions", [len(r) for r in regions], flush=True)
json.dump(regions, open(out/"regions.json", "w"))
build = dict(memory_limit=default_memory_limit(), process_memory_limit=100 * 1024**3, thread_schedule=[12],
             unit_per_process=True, split_budget=2, fold_constants=True, initial_regions=f"layer groups {sizes}",
             official_sdk=True, bf16_parameter_casts=True, lm_graph=which, lmax=LMAX, prefill_tokens=T,
             model_transforms=["lm_static: host embedding/rotary/mask, KV caches as state",
                               "decode: every expert weighted by the gate (dense; SDK refuses top-k->gather)" if which == "decode"
                               else "prefill: every expert weighted by the gate (dense); attention over the T prompt rows, new k/v out, host pads caches"])
write_porting_settings(out, cases=cases, build=build, furyfast=json.load(open("furyfast_snapshot_lm.json")))
t = time.time()
rc = run_adaptive(out/"captured", out/"build",
                  [sys.executable, "-m", "tplmachine.coarse_build", "--official-sdk", "--bf16-parameter-casts"],
                  split_budget=2, memory_limit=build["memory_limit"], process_memory_limit=100 * 1024**3,
                  thread_schedule=(12,), initial_regions=regions, nodes=nodes, unit_per_process=True)
print("rc", rc, f"{time.time() - t:.0f}s", flush=True)
try:
    print("result", json.dumps(json.load(open(out/"build"/"result.json")))[:1200])
except Exception as e:
    print("result unreadable", e)
sys.exit(rc)
