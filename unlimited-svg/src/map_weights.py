"""Match every DAG constant to an original checkpoint tensor (byte-identical), report what is left."""
import hashlib, json, sys, torch
from collections import defaultdict
from safetensors import safe_open
ck = sys.argv[1]; dags = sys.argv[2:]
def h(t): return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
orig = {}; by_hash = defaultdict(list); shapes = {}
with safe_open(ck, "pt") as f:
    for k in f.keys():
        t = f.get_tensor(k); orig[k] = t; shapes[k] = (tuple(t.shape), str(t.dtype)); by_hash[h(t)].append(k)
print("original tensors", len(orig), "GB", round(sum(t.numel()*t.element_size() for t in orig.values())/1e9, 2))
report = {}
for d in dags:
    name = d.rstrip("/").split("/")[-1]
    c = torch.load(f"{d}/weights/{name}.pt", map_location="cpu", weights_only=True)
    hit, miss = {}, {}
    for k, t in c.items():
        ks = by_hash.get(h(t))
        if ks: hit[k] = ks[0]
        else: miss[k] = (tuple(t.shape), str(t.dtype), t.numel()*t.element_size())
    mb = sum(v[2] for v in miss.values())/1e6
    print(name, "constants", len(c), "identical", len(hit), "other", len(miss), f"other MB {mb:.1f}")
    for k, v in list(miss.items())[:12]: print("   ", k, v)
    report[name] = {"identical": hit, "other": {k: list(v) for k, v in miss.items()}}
json.dump(report, open("weight_map.json", "w"), indent=1)
