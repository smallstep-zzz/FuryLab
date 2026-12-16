"""Assemble a standalone .fxbx from a built Qwen4 pack (producer side: needs FuryNo5's tplmachine + fxbx; no compile, no NPU).
usage: qwen4_package.py PACK TOKENIZER_DIR LICENSE OUT.fxbx
The pack and tokenizer are hard-linked into OUT.fxbx.src (same filesystem), so only the .fxbx itself takes new disk space."""
import hashlib, json, os, shutil, sys, urllib.request
from pathlib import Path
from qwen4_adapter import ENGINE_FILES

RELEASE = "ctx96k-0.3"   # catalog release this package is published as; bump for every changed package

MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "849378c8db0d4537b7c6731738147378729d8920"
PACKAGES = ("furiosa-torch", "torch", "transformers", "safetensors", "numpy")


def original_files(names):
    """SHA-256 of the pinned original files that hold the tensors `names`, plus the shard index -> ({file: sha256}, bytes)"""
    get = lambda url: urllib.request.urlopen(url, timeout=120).read()
    index = get(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/model.safetensors.index.json")
    weight_map = json.loads(index)["weight_map"]
    tree = {f["path"]: f for f in json.loads(get(f"https://huggingface.co/api/models/{MODEL}/tree/{REVISION}"))}
    need = sorted({weight_map[n] for n in names})
    files = {n: tree[n]["lfs"]["oid"] for n in need}
    files["model.safetensors.index.json"] = hashlib.sha256(index).hexdigest()
    return files, sum(tree[n]["size"] for n in need)


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.link(os.path.realpath(src), dst)


def stage(pack, tokdir, license_file, src):
    here = Path(__file__).resolve().parent
    pack, tokdir = Path(pack), Path(tokdir)
    man = json.loads((pack / "manifest.json").read_text())
    weights = []
    for path in sorted(pack.rglob("*")):
        rel = path.relative_to(pack).as_posix()
        if not path.is_file() or rel.startswith("layers/") or rel in ("head.safetensors", "host.safetensors"):
            continue                              # rebuilt from the original checkpoint on first run (qwen4_weights)
        name = "pack/" + rel
        link(path, src / name)
        if name.endswith(".safetensors"):
            weights.append({"path": name})
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt"):
        link(tokdir / name, src / "tokenizer" / name)
    code = src / "python/qwen4_rngd"
    code.mkdir(parents=True)
    (code / "__init__.py").write_text("")
    shutil.copyfile(here / "qwen4_adapter.py", code / "adapter.py")
    for name in ENGINE_FILES:
        shutil.copyfile(here / name, code / name)
    shutil.copyfile(license_file, src / "LICENSE")
    (src / "NOTICE").write_text(f"Derived from {MODEL} (Apache-2.0), revision {REVISION}.\n"
                                "Modified: weights quantized (int8 / FP8 where planned) and compiled into RNGD programs; FP8 KV cache.\n")
    dump = lambda name, value: (src / name).write_text(json.dumps(value, indent=1))
    dump("weights_index.json", {"weights": weights})
    dump("execution_plan.json", {"format": "qwen4-whole-graph-pack", "pack": "pack/manifest.json"})
    dump("memory_plan.json", {"allocator": "SDK", "fusion": 8, "mesh": "Single", "device_state": "per request, created at run time"})
    dump("runtime_config.json", {"max_context": man["lmax"], "task": "chat", "compiler_policy": "recorded-runnables-only"})
    import qwen4_port as P
    assert P.REVISION == REVISION
    recipe = json.loads((pack / "recipe.json").read_text())
    files, nbytes = original_files(recipe["sources"] + [P.ngram_name(i) for i in range(P.NGRAM_SHARDS)])
    dump("original_checkpoint.json", {"repo": MODEL, "revision": REVISION, "files": files})
    download_gb = round(nbytes / 1e9)
    from importlib.metadata import version
    dump("manifest.json", {
        "release_version": RELEASE,
        "weights": {"mode": "original_checkpoint", "repo": MODEL, "revision": REVISION},
        "model": {"name": MODEL, "revision": REVISION, "modality": "text-only", "parameters": "35B-A3B"},
        "compatibility": {"packages": {p: version(p) for p in PACKAGES}, "hardware": "rngd", "fusion": 8},
        "runtime": {"adapter": "qwen4_rngd", "bundled_python": {"root": "python", "packages": ["qwen4_rngd"], "entrypoint": "qwen4_rngd.adapter:Adapter"}},
        "context": {"max_tokens": man["lmax"]},
        "io_contract": {"schema_version": 1, "method": "chat",
                        "inputs": {"messages": {"type": "array", "description": "role/content messages (system, user, assistant, tool); prompt tokens + max_new_tokens must fit context.max_tokens"}},
                        "outputs": {"text": {"type": "string", "description": "Answer after </think> (greedy unless temperature is set); empty if max_new_tokens ended inside the reasoning"}, "reasoning": {"type": "string", "description": "Model reasoning before </think>"}, "finish_reason": {"type": "string", "description": "stop or length"}, "tool_calls": {"type": "array", "description": "OpenAI tool calls, present when tools were given and the model used one"}, "metrics": {"type": "object", "description": "Token counts and timings"}},
                        "example_input": {"messages": [{"role": "user", "content": "What is 2+2? Reply briefly."}]},
                        "expected_result": "A short answer containing 4; wording varies. This description is not a measured output."},
        "delivery": {"minimum_fxbex": "0.10.11", "includes": ["compiled programs", "tokenizer", "Python adapter"],
                     "first_run_download": f"{download_gb} GB of original {MODEL} files, downloaded by fxbX at the pinned revision into the Hugging Face cache (HF_HOME); then converted once into about 35 GB under the fxbX cache (QWEN4_WEIGHTS_DIR overrides)",
                     "requires_host": ["RNGD driver", "matching Furiosa SDK"], "trust": "Contains executable Python; use trusted publishers only"}})


if __name__ == "__main__":
    pack, tokdir, license_file, out = sys.argv[1:]
    src = Path(out + ".src")
    src.mkdir(parents=True, exist_ok=False)
    stage(pack, tokdir, license_file, src)
    try:
        from furyno5.fxb_export.package import build
    except ImportError:
        from tplmachine.fxb_export.package import build
    print(build(src, out, standalone=False,    # the n-gram table comes from the original checkpoint
                source_url="https://huggingface.co/" + MODEL, source_revision=REVISION))
