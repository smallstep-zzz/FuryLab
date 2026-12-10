"""NPU end to end: image -> SAM (8 units) -> CLIP+proj -> LM prefill (6 units) -> greedy decode (6 units) -> SVG.
Host: preprocessing, embedding lookup, image-row scatter, rotary rows, masks, argmax.
usage: e2e_npu.py IMAGE MAX_NEW OUT_PREFIX [REF.pt]"""
import sys
import time
from pathlib import Path

import torch
from common import load
from e2e_common import prepare, image_rows
from lm_static import Host
from npu_bundle import Bundle, DEV, setup

LMAX, T = 32768, 512
image, max_new, prefix = sys.argv[1], int(sys.argv[2]), sys.argv[3]
ref = torch.load(sys.argv[4]) if len(sys.argv) > 4 else None
last = lambda d: sorted(Path(d).glob("attempt-*"), key=lambda p: int(p.name.split("-")[1]))[-1] / "bundle"

setup()
tok, model = load()
host = Host(model, LMAX)
ids, mask, x = prepare(tok, image)
n = ids.shape[0]
assert n <= T, n
t = time.time()
sam = Bundle(Path("build_vision/build_1024_sam_blocks/build/attempt-8/bundle"))
clip = Bundle(Path("build_vision/build_1024_clip/build/attempt-1/bundle"))
pre = Bundle(last("build_lm/prefill_512/build"))
dec = Bundle(last("build_lm/decode_32768/build"))
print(f"loaded {len(sam.units)}+{len(clip.units)}+{len(pre.units)}+{len(dec.units)} units in {time.time() - t:.0f}s", flush=True)

with torch.no_grad():
    t0 = time.time()
    feats = clip(sam(x.to(DEV))).to("cpu")                          # [1, 256, 1280]
    emb = host.emb[ids].clone()
    emb[mask] = image_rows(model, feats).to(emb.dtype)
    t1 = time.time()
    r = pre(*[v.to(DEV) for v in host.prefill_inputs(emb, T)])
    logits, kv = r[0], host.caches(list(r[1:]))
    out = [int(logits.to("cpu").float().argmax())]
    t2 = time.time()
    while len(out) < max_new and out[-1] != tok.eos_token_id and n + len(out) <= LMAX:
        r = dec(*[v.to(DEV) for v in host.decode_inputs(out[-1], n + len(out) - 1)], *kv)
        kv = list(r[1:])
        out.append(int(r[0].to("cpu").float().argmax()))
    t3 = time.time()

text = tok.decode(out, skip_special_tokens=False)
print(f"vision {1000 * (t1 - t0):.0f} ms | prefill {1000 * (t2 - t1):.0f} ms | decode {len(out) - 1} tokens {t3 - t2:.1f}s "
      f"({1000 * (t3 - t2) / max(1, len(out) - 1):.1f} ms/token)", flush=True)
Path(prefix + ".txt").write_text(text)
torch.save(dict(ids=ids, tokens=out), prefix + ".pt")
if ref is not None:
    m = next((i for i, (a, b) in enumerate(zip(out, ref["tokens"])) if a != b), min(len(out), len(ref["tokens"])))
    print(f"matches CPU reference for the first {m} of {min(len(out), len(ref['tokens']))} tokens", flush=True)
import re
from xml.etree import ElementTree
svg = re.search(r"<svg\b.*?</svg>", text, re.DOTALL)
if svg:
    try:
        ElementTree.fromstring(svg.group())
        Path(prefix + ".svg").write_text(svg.group())
        print("SVG parses, saved", prefix + ".svg", len(svg.group()), "chars", flush=True)
    except ElementTree.ParseError as e:
        print("SVG does not parse:", e, flush=True)
else:
    print("no complete <svg>...</svg> in the output", flush=True)
print(repr(text[:400]))
