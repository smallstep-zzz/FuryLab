"""end to end on the NPU: chunk prefill vs token-by-token on the same engine: eq.py PACK N [TEXT_REPEAT]"""
import sys, time, json
sys.path[:0] = [__file__.rsplit("/", 1)[0], __file__.rsplit("/", 2)[0]]
import torch, qwen4_engine as E, qwen4_chunk_engine as CE, qwen4_chunk as K, qwen4_port as P
import ngram_local; ngram_local.use()
pack, n = sys.argv[1], int(sys.argv[2])
from tokenizers import Tokenizer
tok = Tokenizer.from_file("/root/.cache/furyfast/q4hf/tokenizer.json")
text = " ".join(f"Item {i}: the {['red','blue','green','old','small'][i % 5]} {['fox','house','river','engine','violin'][(i * 7) % 5]} costs {i * 37 % 911} dollars." for i in range(n // 8 + 2))
ids = tok.encode(text).ids[:n]
assert len(ids) == n
t = time.time(); eng = E.Engine(pack); print(f"engine {time.time() - t:.0f}s", flush=True)
t = time.time(); ch = CE.Chunked(eng); print(f"chunk programs {time.time() - t:.0f}s", flush=True)
mode = sys.argv[3] if len(sys.argv) > 3 else "both"
def single():
    eng.reset(); t = time.time()
    for p in range(n - 1): eng.step(ids[:p + 1], p, False)
    out = eng.step(ids, n - 1, True); return out, time.time() - t
def chunked():
    eng.reset(); t = time.time(); p = 0
    while p + K.C <= n - 1:
        ch.prefill(ids[:p + K.C], p); p += K.C
    mid = time.time() - t; done = p
    for q in range(p, n - 1): eng.step(ids[:q + 1], q, False)
    out = eng.step(ids, n - 1, True); return out, time.time() - t, mid, done
if mode in ("both", "chunk"):
    chunked()   # warm up (n-gram rows from disk)
    c, tc, mid, done = chunked()
    print(f"CHUNK {tc:.2f}s total, {mid:.2f}s for {done} chunked tokens = {mid / max(done, 1) * 1000:.2f} ms/token", flush=True)
    print("chunk top5", c.topk(5).indices.tolist(), [tok.decode([i]) for i in c.topk(5).indices.tolist()])
if mode in ("both", "single"):
    s, ts = single()
    print(f"SINGLE {ts:.2f}s total = {ts / n * 1000:.2f} ms/token", flush=True)
    print("single top5", s.topk(5).indices.tolist(), [tok.decode([i]) for i in s.topk(5).indices.tolist()])
if mode == "both":
    lp, lq = s.log_softmax(-1), c.log_softmax(-1)
    print(f"KL {float((lp.exp() * (lp - lq)).sum()):.5f} top1 same {int(s.argmax()) == int(c.argmax())} speedup {ts / tc:.1f}x")
