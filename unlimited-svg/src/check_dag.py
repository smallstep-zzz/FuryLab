"""Run the same random inputs through the original coarse bundle and the converted runnable DAG; compare outputs."""
import sys, json, torch
from pathlib import Path
from npu_bundle import Bundle, setup
from fxbex.runtime import RunnableDAG
bundle, dag = Path(sys.argv[1]), Path(sys.argv[2])
setup()
cfg = json.loads((dag / "runtime_config.json").read_text())
torch.manual_seed(0)
xs = {n: (torch.randn(s["shape"]) * 0.5).to(getattr(torch, s["dtype"])) if s["dtype"].startswith(("bfloat", "float"))
      else torch.zeros(s["shape"], dtype=getattr(torch, s["dtype"])) for n, s in cfg["inputs"].items()}
if len(sys.argv) > 3:
    exec(open(sys.argv[3]).read())   # optional input fixer (e.g. valid positions)
with torch.no_grad():
    a = Bundle(bundle)(*[x.to("furiosa:0") for x in xs.values()])
    a = [t.cpu().float() for t in (a if isinstance(a, (list, tuple)) else [a])]
    del_ = None
    d = RunnableDAG(dag)
    b = d.predict_tensors(xs)["outputs"]
    b = [b[n].float() for n in cfg["outputs"]]
worst = min(torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0).item() for x, y in zip(a, b))
same = all(torch.equal(x, y) for x, y in zip(a, b))
print("outputs", len(a), len(b), "bitwise equal", same, "worst cos", round(worst, 6))
