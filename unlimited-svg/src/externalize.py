"""Turn the DAGs' bundled constants into original-checkpoint inputs.
usage: externalize.py SRC OUT CHECKPOINT WEIGHT_MAP

SRC/dags/* (from to_dag.py) -> OUT/dags/* where every constant that is an original tensor, or a stack/concat of
original tensors, becomes a DAG input named ck/<name>; OUT/host/weights_source.json says how to build each one from
baidu/Unlimited-SVG. Only derived tables (SAM folded rel-pos) stay as packaged .pt weights. Every rebuilt tensor is
checked bit for bit against the constant it replaces.
"""
import hashlib, json, re, shutil, sys
from pathlib import Path
import torch
from safetensors import safe_open

REPO, REV = "baidu/Unlimited-SVG", "b639846504cd82058351bd2db65da17c4a848b6c"
src, out, ck, wmap = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), json.loads(Path(sys.argv[4]).read_text())
L = "model.layers.{}.mlp."


def derived(short):
    """Recipe for the regrouped LM weights (lm_static.py): stacked experts and gate|up concat."""
    i, kind = re.fullmatch(r"w\.l(\d+)_(gu|dn|sgu)", short).groups()
    p = L.format(i)
    if kind == "gu":
        return {"stack": [{"cat": [f"{p}experts.{e}.gate_proj.weight", f"{p}experts.{e}.up_proj.weight"]} for e in range(64)]}
    if kind == "dn":
        return {"stack": [f"{p}experts.{e}.down_proj.weight" for e in range(64)]}
    s = f"{p}gate_proj.weight" if i == "0" else f"{p}shared_experts.gate_proj.weight"
    return {"cat": [s, s.replace("gate_proj", "up_proj")]}


def build(recipe, f):
    if isinstance(recipe, str):
        return f.get_tensor(recipe)
    if "reshape" in recipe:
        return build(recipe["reshape"], f).reshape(recipe["to"])
    op, parts = next(iter(recipe.items()))
    return (torch.stack if op == "stack" else torch.cat)([build(r, f) for r in parts])


recipes = {}
with safe_open(str(ck), "pt") as f:
    for d in ("sam", "clip", "prefill", "decode"):
        sd, od = src / "dags" / d, out / "dags" / d
        if od.exists():
            shutil.rmtree(od)
        shutil.copytree(sd / "artifacts", od / "artifacts")
        cfg = json.loads((sd / "runtime_config.json").read_text())
        plan = json.loads((sd / "execution_plan.json").read_text())
        (index_item,) = json.loads((sd / "weights_index.json").read_text())["weights"]
        consts = torch.load(sd / "weights" / f"{d}.pt", map_location="cpu", weights_only=True)
        rename, kept = {}, {}
        for name, t in consts.items():
            short = name.split(".fixed.", 1)[-1]
            if name in wmap[d]["identical"]:
                key = wmap[d]["identical"][name]
                new, recipe = "ck/" + key, key
                if tuple(f.get_slice(key).get_shape()) != tuple(t.shape):  # same bytes, e.g. [257,1024] used as [1,257,1024]
                    new, recipe = f"ck/{key}@{'x'.join(map(str, t.shape))}", {"reshape": key, "to": list(t.shape)}
            elif re.fullmatch(r"w\.l\d+_(gu|dn|sgu)", short):
                new, recipe = "ck/" + short[2:], derived(short)
            else:
                kept[name] = t
                continue
            if new not in recipes:
                rebuilt = build(recipe, f)
                assert rebuilt.dtype == t.dtype and rebuilt.shape == t.shape and torch.equal(rebuilt.view(torch.uint8), t.view(torch.uint8)), name
                recipes[new] = recipe
            rename[name] = new
            cfg["inputs"][new] = index_item["tensors"][name]
        for step in plan["steps"]:
            step["inputs"] = [rename.get(n, n) for n in step["inputs"]]
        weights = []
        if kept:
            (od / "weights").mkdir(parents=True)
            torch.save(kept, od / "weights" / f"{d}.pt")
            digest = hashlib.sha256((od / "weights" / f"{d}.pt").read_bytes()).hexdigest()
            weights.append({"path": f"weights/{d}.pt", "sha256": digest,
                            "tensors": {n: index_item["tensors"][n] for n in kept}})
        for fname, value in (("runtime_config.json", cfg), ("execution_plan.json", plan),
                             ("weights_index.json", {"weights": weights}), ("memory_plan.json", {})):
            (od / fname).write_text(json.dumps(value, indent=1) + "\n")
        print(json.dumps({"dag": d, "from_checkpoint": len(rename), "packaged": len(kept),
                          "packaged_MB": round(sum(t.numel() * t.element_size() for t in kept.values()) / 1e6, 1)}))
    for key in ("model.embed_tokens.weight", "model.image_newline", "model.view_seperator"):  # host tables
        recipes["host/" + key] = key

digest = hashlib.sha256()
with ck.open("rb") as stream:
    for block in iter(lambda: stream.read(1 << 24), b""):
        digest.update(block)
(out / "host").mkdir(parents=True, exist_ok=True)
(out / "host/weights_source.json").write_text(json.dumps({
    "checkpoint": {"repo": REPO, "revision": REV, "files": {ck.name: digest.hexdigest()}},
    "tensors": recipes}, indent=1) + "\n")
print(json.dumps({"checkpoint_tensors": len(recipes), "sha256": digest.hexdigest()}))
