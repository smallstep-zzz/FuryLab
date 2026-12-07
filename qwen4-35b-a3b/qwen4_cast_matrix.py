"""Which single dtype casts does this SDK's torch compile path accept on the NPU? usage: qwen4_cast_matrix.py
For each (src, dst): a one-op graph y = x.to(dst) (plus a trivial add so the graph is not an identity), compile, run, compare with CPU."""
import sys, tempfile, json
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import furiosa.torch as ft
from tplmachine.direct_runtime import prepare_model, _restore_runnable
ft.config.set_cpu_fallback(False); ft.set_fusion(8); ft.set_mesh_kind(ft.MeshKind.Single())
DEV = torch.device("furiosa:0")
T = dict(f32=torch.float32, bf16=torch.bfloat16, f16=torch.float16, i32=torch.int32, i8=torch.int8, e4m3=torch.float8_e4m3fn, e5m2=torch.float8_e5m2)


class C(torch.nn.Module):
    def __init__(self, dst): super().__init__(); self.dst = dst
    def forward(self, x): return x.to(self.dst)


def mk(src, n=4096):
    g = torch.Generator().manual_seed(0)
    if src in ("i32",): return torch.randint(-100, 100, (16, 256), generator=g, dtype=torch.int32)
    if src in ("i8",): return torch.randint(-100, 100, (16, 256), generator=g, dtype=torch.int8)
    x = (torch.randn(16, 256, generator=g) * 20)
    return x.to(T[src])


res = {}
for src in ("f32", "bf16", "i32", "i8", "e4m3"):
    for dst in ("f32", "bf16", "i32", "i8", "e4m3", "e5m2"):
        if src == dst: continue
        key = f"{src}->{dst}"
        try:
            x = mk(src)
            with prepare_model(C(T[dst]).eval(), (x,), artifact_root=tempfile.mkdtemp()) as dm:
                parts = dm.export_parts()
                prog = ft.Runnable(_restore_runnable(parts["runnable"])).to(DEV)
                args = [v.to(DEV) for v in parts["runtime_args"]]
                for i, s in enumerate(parts["bindings"]["inputs"]):
                    if s["kind"] == "user_input": args[i] = x.to(DEV)
                y = prog(*args); y = (y[0] if isinstance(y, (list, tuple)) else y).cpu()
            ref = x.to(T[dst])
            res[key] = "ok" if torch.equal(y.float(), ref.float()) else f"ran, mismatch max {float((y.float()-ref.float()).abs().max()):.3g}"
        except Exception as e:
            m = str(e); res[key] = "FAIL " + (m[-160:].replace("\n", " "))
        print(key, res[key], flush=True)
json.dump(res, open("cast_matrix.json", "w"), indent=1)
