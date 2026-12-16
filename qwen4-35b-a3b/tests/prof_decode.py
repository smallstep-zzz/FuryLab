"""Where does one decoded token go? Per-program synchronized timing, host work, and the unsynchronized end-to-end time, at three context lengths."""
import sys, time, glob, collections, json
import furiosa.torch as ft
from fxbex.runtime import Session

path = sys.argv[1]
s = Session(path); s.__enter__()
ad = s.adapter; eng = ad.slots.eng
P = sys.modules["qwen4_port"]
stream = ft.current_stream(P.DEV)
sync = stream.synchronize if hasattr(stream, "synchronize") else stream.sync
print("layers", len(eng.layers), "nc", P.n_kv_chunks(), "LMAX", P.LMAX, "chunk tokens", P.LMAX // P.n_kv_chunks(), "IDX_BUDGET", P.IDX_BUDGET, "IDX_RATIO", P.IDX_RATIO, flush=True)

acc = collections.defaultdict(lambda: [0.0, 0])
active = [False]
sizes = {}

def timed(label, fn, device=True):
    def w(*a, **k):
        if not active[0]:
            return fn(*a, **k)
        if device: sync()
        t = time.perf_counter(); out = fn(*a, **k)
        if device: sync()
        d = time.perf_counter() - t; acc[label][0] += d; acc[label][1] += 1
        if label not in sizes:
            flat = out if isinstance(out, (list, tuple)) else [out]
            sizes[label] = [(tuple(x.shape), x.numel() * x.element_size()) for x in flat if hasattr(x, "shape")]
        return out
    return w

def wrap(obj, label):
    if callable(obj): return timed(label, obj)
    if isinstance(obj, tuple): return tuple(wrap(o, f"{label}[{i}]") for i, o in enumerate(obj))
    if isinstance(obj, dict): return {k: wrap(v, f"{label}.{k}") for k, v in obj.items()}
    return obj

names_a = ("FA_pre", "FA_chunk", "FA_post")
names_i = ("QSA_prep", "QSA_score", "QSA_thr", "QSA_mask")
for L in eng.layers:
    if L["lin"]:
        L["run_m"] = timed("LIN_fused_layer", L["run_m"])
    else:
        L["run_a"] = tuple(timed(n, f) if f else f for n, f in zip(names_a, L["run_a"]))
        if L.get("run_i"):
            ri = L["run_i"]
            L["run_i"] = (timed(names_i[0], ri[0]), timed(names_i[1], ri[1]), {k: timed(f"QSA_thr{k}", v) for k, v in ri[2].items()}, timed(names_i[3], ri[3])) if isinstance(ri[2], dict) else wrap(ri, "QSA")
        L["run_m"] = timed("FA_post", L["run_m"])
eng.head = timed("HEAD", eng.head)
# host work measured on its own (no device sync): token embedding + rope inputs, PLE on the CPU, the final copy of the logits
for meth in ("prepare", "finish"):
    setattr(P.PLE, meth, (lambda orig, nm: (lambda self, *a, **k: timed("host: PLE." + nm, orig, device=False)(self, *a, **k)))(getattr(P.PLE, meth), meth))
P.qsa_cpu = timed("host: qsa_cpu (per layer, incl. waiting for prep)", P.qsa_cpu, device=False)
P.ngram_embed = timed("host:   of which n-gram row lookup", P.ngram_embed, device=False)
for fn in ("rope_inputs", "write_mask", "kb_inputs"):
    setattr(P, fn, timed("host: " + fn, getattr(P, fn), device=False))

def run(label, prompt_tokens, n=40):
    text = "The history of computing is long. " * (prompt_tokens // 7)
    msgs = [{"role": "user", "content": text + " Now write a long story about a robot."}]
    active[0] = False
    r = ad.chat(msgs, 1)                                    # prefill (and prefix cache) outside the measurement
    plen = r["metrics"]["prompt_tokens"]
    # end to end, no extra synchronisation
    r = ad.chat(msgs, n, enable_thinking=False)
    e2e = r["metrics"]["decode_seconds"] / max(1, r["metrics"]["output_tokens"] - 1) * 1000
    acc.clear(); active[0] = True
    r = ad.chat(msgs, n, enable_thinking=False)
    active[0] = False
    steps = acc["HEAD"][1]
    print(f"\n=== {label}: prompt {plen} tokens, {steps} decode steps; end-to-end (unsynchronised) {e2e:.1f} ms/token", flush=True)
    total = 0.0
    rows = sorted(acc.items(), key=lambda kv: -kv[1][0])
    for k, (t, c) in rows:
        if not k.startswith("host"): total += t
        print(f"  {k:34s} {t / steps * 1000:7.2f} ms/token  {c / steps:6.1f} calls/token  {t / max(c,1) * 1000:7.3f} ms/call", flush=True)
    print(f"  sum of synchronized device programs: {total / steps * 1000:.1f} ms/token", flush=True)

run("short context", 40)
run("~3.5k context", 3500)
print("\nboundary tensors per call (shape, bytes) of each program's outputs:")
for k, v in sizes.items():
    print(f"  {k:12s} outputs {len(v)}, total {sum(b for _, b in v)/1024:.1f} KiB; largest {max(v, key=lambda x: x[1]) if v else None}")
s.__exit__(None, None, None)
