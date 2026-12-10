"""Assemble Unlimited-SVG-BF16.fxbx from the four converted runnable DAGs + bundled adapter + host tables.
usage: build_package.py WORK VERSION   (WORK/src/dags/* and host/weights_source.json from externalize.py must exist)
Weights are not bundled: the adapter downloads the original checkpoint named in host/weights_source.json."""
import hashlib
import importlib.metadata as md
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parent))
from common import M, load
from lm_static import Host

REPO, REV = "baidu/Unlimited-SVG", "b639846504cd82058351bd2db65da17c4a848b6c"
NAME = "Unlimited-SVG-BF16"
work, version = Path(sys.argv[1]), sys.argv[2]
src = work / "src"
for sub in ("host", "python/fury_unlimited_svg", "licenses", "assets", "provenance"):
    (src / sub).mkdir(parents=True, exist_ok=True)

# host tables: rotary rows for the compiled KV length (embedding, newline, separator come from the checkpoint)
tok, model = load()
host = Host(model, 32768)
save_file({"cos": host.cos.contiguous(), "sin": host.sin.contiguous()}, str(src / "host/host.safetensors"))
cfg = json.loads((Path(M) / "config.json").read_text())
(src / "host/config.json").write_text(json.dumps({"bos_token_id": cfg["bos_token_id"], "eos_token_id": cfg["eos_token_id"],
                                                   "image_size": 1024, "prompt_rows": 512, "kv_length": 32768}, indent=1))
for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
    shutil.copyfile(Path(M) / f, src / "host" / f)
del model

here = Path(__file__).parent
shutil.copyfile(here / "pkg_adapter.py", src / "python/fury_unlimited_svg/adapter.py")
(src / "python/fury_unlimited_svg/__init__.py").write_text("")
shutil.copyfile(Path(M) / "assets/logo.png", src / "assets/sample.png")
shutil.copyfile(Path(M) / "LICENSE", src / "licenses/LICENSE-Unlimited-SVG.txt")
(src / "licenses/NOTICE.txt").write_text(
    f"Original model, tokenizer and sample image: {REPO}@{REV} (MIT License, Copyright (c) 2026 Baidu).\n"
    "Model weights are not bundled: at load the adapter downloads the original checkpoint (SHA-256 checked) and stacks\n"
    "MoE gate|up experts as host/weights_source.json lists. Bundled weight data is only the SAM relative-position tables\n"
    "derived from the original weights (folded into q/k, window padding); no retraining.\n"
    "Compiled with the Furiosa SDK 2026.4.0 through FuryNo5; adapter and packaging: FHA. SDK libraries are not bundled.\n")
for p in [here / d / "porting_settings.json" for d in ("build_vision/build_1024_sam_blocks", "build_vision/build_1024_clip", "build_lm/prefill_512", "build_lm/decode_32768")]:
    dest = src / "provenance" / (p.parent.name + ".porting_settings.json")
    if not dest.exists():
        shutil.copyfile(p, dest)

packages = {p: md.version(p) for p in ("torch", "furiosa-torch", "furiosa-tcc", "fxbx", "safetensors", "tokenizers", "numpy", "Pillow")}
manifest = {
    "model": {"name": NAME, "cli_identifier": NAME, "architecture": "DeepSeek-VL2 style vision encoder + DeepSeek-V2 MoE LM, image to SVG"},
    "release_version": version,
    # FHA publisher's mixed mode: small derived tables packaged, model weights from the original files listed in original_checkpoint.json
    "weights": {"mode": "packaged_with_original_checkpoint", "repo": REPO, "revision": REV, "recipe": "host/weights_source.json"},
    "compatibility": {"fusion": 8, "hardware": "rngd", "packages": packages},
    "runtime": {"adapter": "native_hf_detector",  # selects the bundled adapter(root, report, stack) calling convention
                "bundled_python": {"root": "python", "entrypoint": "fury_unlimited_svg.adapter:Adapter",
                                   "packages": ["fury_unlimited_svg"]}},
    "io_contract": {
        "schema_version": 1, "method": "predict",
        "inputs": {"image": {"type": "image_path", "required": True, "description": "Existing image path on the RNGD host (padded to 1024x1024)"},
                   "max_new_tokens": {"type": "integer", "default": 32492, "description": "Generated token limit, 1..32492 (KV 32768 minus the 276 prompt tokens)"}},
        "outputs": {"svg": {"type": "string", "description": "First <svg>...</svg> of the generated text (raw text if none)"},
                    "image_path": {"type": "image_path", "description": "The SVG saved as a file when it parses (shown as an image by fxbx serve 0.10.19+)"},
                    "complete": {"type": "boolean"}, "valid_xml": {"type": "boolean"}, "tokens": {"type": "integer"},
                    "finished": {"type": "boolean", "description": "Stopped at the end-of-sequence token"},
                    "timing_ms": {"type": "object"}, "precision": {"type": "string"}},
        "example_input": {"image": {"$asset": "assets/sample.png"}, "max_new_tokens": 4096},
        "expected_result": "SVG text reconstructing the image; CPU tokenization/pre/post-processing, NPU neural graphs"},
}
# root metadata the package format requires: the chain of sub-DAGs, every packaged weight file, declared memory
dags = ["sam", "clip", "prefill", "decode"]
(src / "execution_plan.json").write_text(json.dumps({"format": "chained-runnable-dags-v1", "device_config": {"fusion": 8, "mesh": "single"},
    "dags": [f"dags/{d}" for d in dags], "host": "host/host.safetensors", "driver": "bundled adapter (greedy decode loop)"}, indent=1))
weights, wbytes = [], 0
for d in dags:
    for w in json.loads((src / "dags" / d / "weights_index.json").read_text())["weights"]:
        weights.append({"path": f"dags/{d}/{w['path']}", "sha256": w["sha256"]})
        wbytes += sum(torch.Size(t["shape"]).numel() * 2 for t in w["tensors"].values())
weights.append({"path": "host/host.safetensors"})
seen = {}  # original-checkpoint inputs on the device, shared across units
for d in dags:
    for n, spec in json.loads((src / "dags" / d / "runtime_config.json").read_text())["inputs"].items():
        if n.startswith("ck/"):
            seen[n] = torch.Size(spec["shape"]).numel() * 2
wbytes += sum(seen.values())
(src / "weights_index.json").write_text(json.dumps({"weights": weights}, indent=1))
(src / "runtime_config.json").write_text(json.dumps({"image_size": 1024, "prompt_rows": 512, "kv_length": 32768,
    "precision": "BF16", "decode": "greedy", "prompt": "<image> SVG:"}, indent=1))
from fxbex.memory import stateful_plan
# KV: 12 layers x (k, v) x [10 heads, 32768, 128] bf16; a decode step holds the old and the new cache
memory = stateful_plan(int(wbytes), [{"name": "kv_cache", "shape": [24, 10, 32768, 128], "dtype": "bfloat16",
                                       "resident_copies": 1, "maximum_copies": 2}])
assert memory["admission"].get("status", "admitted") != "rejected", memory["admission"]
(src / "memory_plan.json").write_text(json.dumps(memory, indent=1))
(src / "original_checkpoint.json").write_text(json.dumps(
    json.loads((src / "host/weights_source.json").read_text())["checkpoint"], indent=1) + "\n")
(src / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
from tplmachine.fxb_export.package import build
output = work / f"{NAME}.fxbx"
build(src, output, standalone=False, source_url=f"https://huggingface.co/{REPO}", source_revision=REV)
digest = hashlib.sha256()
with output.open("rb") as f:
    for block in iter(lambda: f.read(1 << 24), b""):
        digest.update(block)
print(json.dumps({"package": str(output), "GB": round(output.stat().st_size / 1e9, 2), "sha256": digest.hexdigest()}))
