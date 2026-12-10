"""1024px vision in two whole-graph units (user decision 2026-12-09): sam (image -> f1) and clip (f1 -> tokens).
Each unit is compiled whole (split_budget=0, 100GiB, 12 threads) with the 1024 split plan.
usage: build_two_1024.py sam|clip OUTDIR PLAN_JSON"""
import json, sys, time
import torch
from common import load, Vision
from unmasked_attn import unmask_global_attention
from tplmachine.coarse_export import build_whole


class Sam(torch.nn.Module):
    def __init__(self, v):
        super().__init__()
        self.sam = v.sam

    def forward(self, image):
        return self.sam(image)


class ClipProj(torch.nn.Module):
    """CLIP reads the image only for its batch size, so the SAM features are the one input."""
    def __init__(self, v):
        super().__init__()
        self.clip, self.proj = v.clip, v.proj

    def forward(self, f1):
        f2 = self.clip(f1, f1)
        return self.proj(torch.cat((f2[:, 1:], f1.flatten(2).permute(0, 2, 1)), dim=-1))


part, out, plan = sys.argv[1], sys.argv[2], sys.argv[3]
tok, model = load()
g = torch.Generator().manual_seed(0)
img = lambda: (torch.rand(1, 3, 1024, 1024, generator=g) * 2 - 1).to(torch.bfloat16)
a, b = img(), img()
v = Vision(model).eval()
with torch.no_grad():
    ref = v(a)
    print("unmasked global blocks", unmask_global_attention(v.sam), flush=True)
    fa, fb = v.sam(a), v.sam(b)
    two = ClipProj(v)(fa)
cos = torch.nn.functional.cosine_similarity(ref.float().flatten(), two.float().flatten(), dim=0).item()
print("f1", tuple(fa.shape), "two-part vs original cos", f"{cos:.6f}", flush=True)
assert cos > 0.995, cos
unit, cases = (Sam(v), {"a": (a,), "b": (b,)}) if part == "sam" else (ClipProj(v), {"a": (fa,), "b": (fb,)})
torch.save({"input": cases["a"][0], "output": unit(cases["a"][0]).detach()}, f"vision_ref_1024_{part}.pt")
t = time.time()
rc = build_whole(unit.eval(), cases, out, fold_constants=True, process_memory_limit=100 * 1024**3,
                 thread_schedule=(12,), split_budget=0, split_plan=plan,
                 furyfast=json.load(open("furyfast_snapshot.json")))
print("rc", rc, f"{time.time()-t:.0f}s", flush=True)
for f in ("captured/contract.json", "build/result.json"):
    try:
        print(f, json.dumps(json.load(open(f"{out}/{f}")))[:1200])
    except Exception as e:
        print(f, "unreadable", e)
sys.exit(rc)
