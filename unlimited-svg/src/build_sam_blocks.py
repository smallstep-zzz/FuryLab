"""1024px SAM in 8 compile units cut at block boundaries (user 2026-12-09: fewest units under 100GiB).
Global attention and window attention have the rel-pos mask folded into q.k, window blocks pad to 6x6
windows (FURYNO5_ISSUES #11, #16). Units: [embed+w0+w1] [g2] [w3+w4] [g5] [w6+w7] [g8] [w9+w10] [g11+neck].
Each unit compiles whole in a fresh process (100GiB, 12 threads); a unit over the cap may be split at a
module boundary (split_budget 4). usage: build_sam_blocks.py OUTDIR"""
import json, re, sys, time
from pathlib import Path
import torch
from common import load, Vision
from unmasked_attn import unmask_global_attention, pad_windows
from tplmachine.coarse_export import capture_stage, write_porting_settings
from tplmachine.coarse_adaptive import run_adaptive
from tplmachine.coarse_build import default_memory_limit

UNIT = {0: 0, 1: 0, 2: 1, 3: 2, 4: 2, 5: 3, 6: 4, 7: 4, 8: 5, 9: 6, 10: 6, 11: 7}


class Sam(torch.nn.Module):
    def __init__(self, v):
        super().__init__()
        self.sam = v.sam

    def forward(self, image):
        return self.sam(image)


out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=False)
tok, model = load()
v = Vision(model).eval()
g = torch.Generator().manual_seed(0)
img = lambda: (torch.rand(1, 3, 1024, 1024, generator=g) * 2 - 1).to(torch.bfloat16)
a, b = img(), img()
with torch.no_grad():
    ref = v.sam(a)
    print("unmasked", unmask_global_attention(v.sam, windows=True), "padded windows", pad_windows(v.sam), flush=True)
    new = v.sam(a)
cos = torch.nn.functional.cosine_similarity(ref.float().flatten(), new.float().flatten(), dim=0).item()
print("sam out", tuple(new.shape), f"transformed vs original bf16 cos {cos:.6f}", flush=True)
assert cos > 0.995, cos
torch.save({"input": a, "output": new}, "vision_ref_1024_sam_blocks.pt")
unit = Sam(v).eval()
cases = {"a": (a,), "b": (b,)}
capture_stage(unit, cases, out/"captured", fold_constants=True)

exported = torch.export.load(out/"captured"/"stage.pt2")
nodes = [dict(name=n.name, modules=[str(i[0]) for i in n.meta.get("nn_module_stack", {}).values()])
         for n in exported.module().graph.nodes if n.op in ("call_function", "call_method")]
del exported
regions, cur = [[] for _ in range(8)], 0
for n in nodes:
    blocks = [int(m.group(1)) for s in n["modules"] for m in [re.search(r"blocks\.(\d+)", s)] if m]
    cur = max(cur, UNIT[blocks[-1]]) if blocks else cur  # outside blocks: stays with the unit before (neck -> last)
    regions[cur].append(n["name"])
print("regions", [len(r) for r in regions], flush=True)
assert all(regions), [len(r) for r in regions]
json.dump(regions, open(out/"regions.json", "w"))

build = dict(memory_limit=default_memory_limit(), process_memory_limit=100 * 1024**3, thread_schedule=[12],
             unit_per_process=True, split_budget=4, fold_constants=True, initial_regions="regions.json (8 block units)",
             official_sdk=True, bf16_parameter_casts=True,
             model_transforms=["unmask_global_attention(windows=True)", "pad_windows(extra=1)"])
write_porting_settings(out, cases=cases, build=build, furyfast=json.load(open("furyfast_snapshot.json")))
t = time.time()
rc = run_adaptive(out/"captured", out/"build",
                  [sys.executable, "-m", "tplmachine.coarse_build", "--official-sdk", "--bf16-parameter-casts"],
                  split_budget=4, memory_limit=build["memory_limit"], process_memory_limit=100 * 1024**3,
                  thread_schedule=(12,), initial_regions=regions, nodes=nodes, unit_per_process=True)
print("rc", rc, f"{time.time()-t:.0f}s", flush=True)
try:
    print("result", json.dumps(json.load(open(out/"build"/"result.json")))[:1200])
except Exception as e:
    print("result unreadable", e)
sys.exit(rc)
