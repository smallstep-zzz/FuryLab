"""Run the compiled SAM (8 units) and CLIP+proj bundles on NPU by replaying their captures, and compare with CPU references."""
import json
import sys
import time
from pathlib import Path

import torch
import furiosa.torch as sdk
from fxbex.replay import replay
from safetensors.torch import load_file

DEV = "furiosa:0"  # default logical device = npu1 on this server
SAM = Path("build_vision/build_1024_sam_blocks/build/attempt-8/bundle")
CLIP = Path("build_vision/build_1024_clip/build/attempt-1/bundle")


class Bundle:
    def __init__(self, root):
        m = json.loads((root / "stage.json").read_text())
        assert m["schema"] == "coarse-stage-bundle.v1"
        config = sdk.config.CompilerConfig(implicit_type_casting=True, implicit_type_casting_all_activation=False)
        self.units = {}
        for name, d in m["units"].items():
            graph = torch.export.load(root / d["prepared"])
            with replay(root / d["capture"], guard_native=True) as st:
                mod = sdk.CompileModule.from_exported(graph, compiler_config=config)
            assert st.replay_hits == 1 and not st.compile_calls, (name, st.replay_hits, st.compile_calls)
            self.units[name] = mod.to(DEV)
        self.fixed = {k: v.to(DEV) for k, v in load_file(str(root / m["fixed"])).items()}
        self.dispatch = json.loads((root / m["dispatch"]).read_text())

    def __call__(self, *args):
        env = {}

        def dec(v):
            if "ref" in v:
                return env[v["ref"]]
            for kind, f in (("tuple", tuple), ("list", list)):
                if kind in v:
                    return f(dec(x) for x in v[kind])
            raise ValueError(v)

        for row in self.dispatch["instructions"]:
            op = row["op"]
            if op == "placeholder":
                val = args[row["index"]]
            elif op == "get_attr":
                val = self.fixed[row["key"]]
            elif op == "call_module":
                val = self.units[row["target"]](*dec(row["args"]))
            elif op == "getitem":
                val = dec(row["container"])[row["index"]]
            elif op == "output":
                val = dec(row["value"])
                while isinstance(val, (tuple, list)) and len(val) == 1:
                    val = val[0]
                return val
            else:
                raise ValueError(op)
            env[row["name"]] = val


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def timed(f, x, n=5):
    f(x).to("cpu")  # warm-up
    t = time.perf_counter()
    for _ in range(n):
        y = f(x)
    y = y.to("cpu")
    return y, (time.perf_counter() - t) / n


sdk.set_fusion(8)  # bundles were compiled for a whole chip (8 PEs)
sdk.config.set_cpu_fallback(False)
print("devices", torch.furiosa.get_available_devices(), flush=True)
sam_ref = torch.load("vision_ref_1024_sam_blocks.pt")
clip_ref = torch.load("vision_ref_1024_clip.pt")
orig = torch.load("vision_ref_1024.pt")
print("same image as original reference:", torch.equal(sam_ref["input"], orig["input"]), flush=True)

t = time.perf_counter()
sam, clip = Bundle(SAM), Bundle(CLIP)
print(f"loaded {len(sam.units)}+{len(clip.units)} units by replay in {time.perf_counter() - t:.0f}s", flush=True)

f1, ts = timed(sam, sam_ref["input"].to(DEV))
print(f"SAM npu vs cpu(transformed) cos {cos(f1, sam_ref['output']):.6f}  max|d| {(f1.float() - sam_ref['output'].float()).abs().max():.4f}  {ts * 1000:.1f} ms", flush=True)
tok, tc = timed(clip, clip_ref["input"].to(DEV))
print(f"CLIP+proj npu vs cpu cos {cos(tok, clip_ref['output']):.6f}  {tc * 1000:.1f} ms", flush=True)
end = clip(f1.to(DEV)).to("cpu")
print(f"vision chain npu vs original cpu cos {cos(end, orig['output']):.6f}", flush=True)
print("RESULT", json.dumps(dict(sam=cos(f1, sam_ref["output"]), clip=cos(tok, clip_ref["output"]), chain=cos(end, orig["output"]), sam_ms=ts * 1000, clip_ms=tc * 1000)))
sys.exit(0)
