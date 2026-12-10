"""Convert a coarse stage bundle (stage.json + dispatch.json + fixed.safetensors) into a fxbX runnable-dag-v1 folder.

Each unit is loaded by replaying its capture (no compiler call) and its SDK Runnable is serialized. The Runnable takes
module_weight.flatten_inputs(args) in order; positions that are not one of the user args are the unit's own weights
and are bundled as constants. usage: to_dag.py BUNDLE OUT NAME
"""
import hashlib
import json
import sys
from pathlib import Path

import torch
import furiosa.torch as ft
from fxbex.replay import replay
from safetensors.torch import load_file

bundle, out, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
(out / "artifacts").mkdir(parents=True, exist_ok=False)
(out / "weights").mkdir()
stage = json.loads((bundle / "stage.json").read_text())
dispatch = json.loads((bundle / stage["dispatch"]).read_text())["instructions"]
fixed = load_file(str(bundle / stage["fixed"]))
cfg = ft.config.CompilerConfig(implicit_type_casting=True, implicit_type_casting_all_activation=False)


def spec(t):
    return {"shape": list(t.shape), "dtype": str(t.dtype).removeprefix("torch.")}


def flat(v):
    if "ref" in v:
        return [v["ref"]]
    for kind in ("tuple", "list"):
        if kind in v:
            return [n for x in v[kind] for n in flat(x)]
    raise ValueError(v)


env, steps, constants, specs, inputs = {}, [], {}, {}, {}
for row in dispatch:
    op = row["op"]
    if op == "placeholder":
        env[row["name"]] = [f"in{row['index']}"]
    elif op == "get_attr":
        key = f"{name}.fixed.{row['key']}"
        constants[key] = fixed[row["key"]].contiguous()
        env[row["name"]] = [key]
    elif op == "call_module":
        unit = row["target"]
        d = stage["units"][unit]
        graph = torch.export.load(bundle / d["prepared"])
        with replay(bundle / d["capture"], guard_native=True) as st:
            mod = ft.CompileModule.from_exported(graph, compiler_config=cfg)
        assert st.replay_hits == 1 and not st.compile_calls, (unit, st.replay_hits, st.compile_calls)
        rec = mod.output_reconstructor
        assert not rec.passthrough_pairs and not rec.zero_sized_tensor_info.output_indices_and_tensors, unit
        users = [n for n in graph.graph.nodes if n.op == "placeholder"
                 and n.name in {s.arg.name for s in graph.graph_signature.input_specs if s.kind.name == "USER_INPUT"}]
        markers = [torch.zeros(n.meta["val"].shape, dtype=n.meta["val"].dtype) for n in users]
        arg_names = flat(row["args"])
        assert len(arg_names) == len(markers), (unit, len(arg_names), len(markers))
        for a, m in zip(arg_names, markers):
            env_name = env[a][0]
            if env_name.startswith("in"):
                inputs[env_name] = spec(m)
        order = mod.module_weight.flatten_inputs(tuple(markers), {})
        step_in = []
        for i, t in enumerate(order):
            hit = [j for j, m in enumerate(markers) if t is m]
            if hit:
                step_in.append(env[arg_names[hit[0]]][0])
            else:
                key = f"{name}.{unit}.w{i}"
                constants[key] = t.detach().contiguous()
                step_in.append(key)
        out_vals = list(graph.graph.output_node().args[0])
        assert list(rec.output_reconstruction_indices) == list(range(len(out_vals))), unit
        outs = [f"{name}.{unit}.o{j}" for j in range(len(out_vals))]
        for o, v in zip(outs, out_vals):
            specs[o] = spec(v.meta["val"])
        raw = bytes(mod.runnable._inner.serialize())
        (out / "artifacts" / f"{unit}.runnable").write_bytes(raw)
        steps.append({"id": unit, "artifact": f"artifacts/{unit}.runnable", "inputs": step_in, "outputs": outs})
        env[row["name"]] = outs
        print(unit, "inputs", len(step_in), "outputs", len(outs), "runnable MB", round(len(raw) / 1e6, 1), flush=True)
        del mod
    elif op == "getitem":
        env[row["name"]] = [env[row["container"]["ref"]][row["index"]]]
    elif op == "output":
        outputs = [env[n][0] if len(env[n]) == 1 else None for n in flat(row["value"])]
        if len(outputs) == 1 and outputs[0] is None:  # a unit's whole tuple returned directly
            outputs = env[flat(row["value"])[0]]
        assert None not in outputs
    else:
        raise ValueError(op)

order_in = sorted(inputs, key=lambda n: int(n[2:]))
assert order_in == [f"in{i}" for i in range(len(order_in))], order_in
torch.save(constants, out / "weights" / f"{name}.pt")
digest = hashlib.sha256((out / "weights" / f"{name}.pt").read_bytes()).hexdigest()


def save(fname, value):
    (out / fname).write_text(json.dumps(value, indent=1) + "\n")


save("execution_plan.json", {"format": "runnable-dag-v1", "device_config": {"fusion": 8, "mesh": "single"}, "steps": steps})
save("weights_index.json", {"weights": [{"path": f"weights/{name}.pt", "sha256": digest,
                                         "tensors": {k: spec(v) for k, v in constants.items()}}]})
save("runtime_config.json", {"inputs": {n: inputs[n] for n in order_in}, "outputs": outputs,
                             "tensor_specs": {o: specs[o] for o in outputs}})
save("memory_plan.json", {})
print(json.dumps({"dag": name, "steps": len(steps), "inputs": len(order_in), "outputs": len(outputs),
                  "constants_GB": round(sum(v.numel() * v.element_size() for v in constants.values()) / 1e9, 2)}))
