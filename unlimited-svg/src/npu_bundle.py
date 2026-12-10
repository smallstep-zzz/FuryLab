"""Run a compiled coarse bundle on NPU: load every unit by replaying its capture (no recompile), dispatch on device."""
import json
from pathlib import Path

import torch
import furiosa.torch as sdk
from fxbex.replay import replay
from safetensors.torch import load_file

DEV = "furiosa:0"  # with set_fusion(8): the whole default chip (npu1 on this server)


def setup():
    sdk.set_fusion(8)  # bundles are compiled for a whole chip (8 PEs)
    sdk.config.set_cpu_fallback(False)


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
                env.clear()  # dec refers to itself, so env sits in a cycle; free the intermediates (2 GB of KV in decode) now, not at gc
                return val
            else:
                raise ValueError(op)
            env[row["name"]] = val


