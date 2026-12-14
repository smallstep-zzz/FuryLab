"""The package ships compiled programs only; the pack's weight files are rebuilt from the original checkpoint on first run.
The pack builder is replayed on the CPU with `make` replaced by plain module construction, and every tensor is checked byte for byte
against the digest recorded from the pack the programs were verified with.
  qwen4_weights.py derive PACK PLAN            write PACK/recipe.json (producer side)"""
import contextlib, hashlib, json, os, shutil, sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import qwen4_port as P
import qwen4_engine as E

SETTINGS = dict(LMAX="lmax", KVW="kv_write", QSA_KB="qsa_kb", QSA_SEG="qsa_seg", ATT8="att8", HEAD8="head8")


def digest(t):
    raw = t.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(f"{t.dtype} {tuple(t.shape)}".encode() + memoryview(raw)).hexdigest()


def state(module):
    return {**dict(module.named_parameters(remove_duplicate=False)), **dict(module.named_buffers(remove_duplicate=False))}


@contextlib.contextmanager
def cpu_builder(man, on_module, fetch=None):
    """qwen4_port set up as when the pack was built, but constructing modules instead of compiling them"""
    names = ["DEV", "make", "CUR", "HOOK", *SETTINGS] + (["fetch"] if fetch else [])
    saved = {n: getattr(P, n) for n in names}

    def make(cls, W, hcw, int8, example):
        on_module(*P.CUR, (cls(W, hcw, int8) if hcw is not None else cls(W)).eval())
        return None, 0
    try:
        for name, key in SETTINGS.items():
            setattr(P, name, man[key])
        P.DEV, P.make, P.HOOK = torch.device("cpu"), make, None
        if fetch:
            P.fetch = fetch
        yield
    finally:
        for name, value in saved.items():
            setattr(P, name, value)


def replay(man, plan):
    """calls every module construction of the pack: the layers (role "m" last), then the output head"""
    P.build(man["n_layers"], plan)
    P.CUR = ("head", "head")
    hn = P.LM + "hyper_connection_mixer."
    got = P.fetch_many([hn + v for v in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight")] + ["lm_head.weight"])
    P.make(P.Head, dict(lm=got["lm_head.weight"], hn=got[hn + "hc_norm.weight"], hd=got[hn + "input_mix_weight_down.weight"],
                        hu=got[hn + "input_mix_weight_up.weight"]), None, P.HEAD8, ())


def weight_file(i):
    return "head.safetensors" if i == "head" else f"layers/L{i:02d}.safetensors"


def derive(pack, plan_path):
    pack = Path(pack)
    man, plan = json.loads((pack / "manifest.json").read_text()), json.loads(Path(plan_path).read_text())
    recipe, sources, pending = {"files": {}}, set(), {}
    original = P.fetch

    def recording(name, rows=None):
        sources.add(name)
        return original(name, rows)

    def on_module(i, role, module):
        if i not in pending:
            pending[i] = (load_file(pack / weight_file(i)), {})
        tensors, found = pending[i]
        by_digest = {digest(v): k for k, v in state(module).items()}
        for key, value in tensors.items():
            if key.split(".")[0] == role:
                d = digest(value)
                if d not in by_digest:
                    raise ValueError(f"layer {i} {key} {tuple(value.shape)} {value.dtype}: not a parameter of {type(module).__name__}")
                found[key] = [role, by_digest[d], d]
        if role in ("m", "head"):
            if set(found) != set(tensors):
                raise ValueError(f"layer {i}: unmatched tensors {sorted(set(tensors) - set(found))[:5]}")
            recipe["files"][weight_file(i)] = found
            del pending[i]
            print("derived", weight_file(i), len(found), flush=True)

    with cpu_builder(man, on_module, recording):
        replay(man, plan)
        recipe["host"] = {k: digest(v) for k, v in E.host_weights().items()}
    recipe["sources"], recipe["plan"] = sorted(sources), plan
    assert not pending and len(recipe["files"]) == man["n_layers"] + 1
    (pack / "recipe.json").write_text(json.dumps(recipe))


def materialize(pack, folder, out):
    """pack/recipe.json + the original checkpoint folder -> out/{layers,head,host}.safetensors (skipped when already there)"""
    pack, folder, out = Path(pack), Path(folder), Path(out)
    if (out / "done").is_file():
        return out
    man, recipe = json.loads((pack / "manifest.json").read_text()), json.loads((pack / "recipe.json").read_text())
    weight_map = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    out.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out.parent).free < 40e9:
        raise RuntimeError(f"Converting the Qwen4 weights needs 40 GB free under {out.parent} (set QWEN4_WEIGHTS_DIR)")
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    (tmp / "layers").mkdir(parents=True, exist_ok=True)

    def fetch(name, rows=None):
        with safe_open(folder / weight_map[name], framework="pt") as f:
            return f.get_tensor(name)

    def checked(name, tensor, expected):
        if digest(tensor) != expected:
            raise RuntimeError(f"Converted tensor differs from the verified pack: {name}")
        return tensor.detach().contiguous().clone()

    pending = {}

    def on_module(i, role, module):
        have = state(module)
        for key, (r, name, expected) in recipe["files"][weight_file(i)].items():
            if r == role:
                pending[key] = checked(f"{weight_file(i)}:{key}", have[name], expected)
        if role in ("m", "head"):
            save_file(pending, tmp / weight_file(i))
            pending.clear()
            print("converted", weight_file(i), file=sys.stderr, flush=True)

    try:
        with cpu_builder(man, on_module, fetch), torch.no_grad():
            replay(man, recipe["plan"])
            host = E.host_weights()
            save_file({k: checked("host:" + k, v, recipe["host"][k]) for k, v in host.items()}, tmp / "host.safetensors")
        (tmp / "done").write_text("")
        if out.exists():
            shutil.rmtree(out)
        tmp.rename(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


if __name__ == "__main__":
    assert sys.argv[1] == "derive"
    derive(sys.argv[2], sys.argv[3])
    print("RECIPE OK")
