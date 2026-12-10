"""NPU: decode bundle (6 units) on the captured case b vs its CPU reference outputs."""
import time
import torch
from safetensors.torch import load_file
from npu_bundle import Bundle, DEV, setup

setup()
s = load_file("build_lm/decode_32768/captured/samples.safetensors")
n_in, n_out = 29, 25
x = [s[f"b_x{i}"] for i in range(n_in)]
ref = [s[f"b_y{i}"] for i in range(n_out)]
t = time.time()
dec = Bundle(__import__("pathlib").Path("build_lm/decode_32768/build/attempt-6/bundle"))
print(f"loaded {len(dec.units)} units in {time.time() - t:.0f}s", flush=True)
xd = [v.to(DEV) for v in x]
y = dec(*xd)
y0 = y[0].to("cpu")
cos = lambda a, b: torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()
print(f"logits cos {cos(y0, ref[0]):.6f} argmax npu {int(y0.float().argmax())} cpu {int(ref[0].float().argmax())}", flush=True)
for i in (1, 2, 23, 24):
    print(f"kv out {i} cos {cos(y[i].to('cpu'), ref[i]):.6f}", flush=True)
for _ in range(2):
    y = dec(*xd)
y[0].to("cpu")
t = time.time()
for _ in range(10):
    y = dec(*xd)
y[0].to("cpu")
print(f"decode step {(time.time() - t) / 10 * 1000:.1f} ms (inputs resident, KV not chained)", flush=True)
