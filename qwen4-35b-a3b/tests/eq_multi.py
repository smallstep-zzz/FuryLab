"""second turn on a cached (not chunk-aligned) prefix must answer like a fresh run: eq_multi.py PACK"""
import sys
sys.path[:0] = [__file__.rsplit("/", 1)[0], __file__.rsplit("/", 2)[0]]
import torch, qwen4_engine as E, qwen4_chunk_engine as CE, qwen4_daemon as D, qwen4_adapter as A
import ngram_local; ngram_local.use()
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/root/.cache/furyfast/q4hf")
eng = E.Engine(sys.argv[1]); chunk = CE.Chunked(eng)
a = A.Adapter.__new__(A.Adapter); a.tokenizer = tok; a.requests = 0


def slots():
    s = D.Slots(eng, 1); s.chunk = chunk
    return s


filler = " ".join(f"Entry {i}: locker {i * 13 % 997} holds a {['map', 'coin', 'key', 'letter', 'ring'][i % 5]}." for i in range(220))
first = [{"role": "user", "content": "The secret word is MARIGOLD. Locker list follows.\n" + filler + "\nReply with OK."}]
a.slots = slots()
r1 = a.chat(first, 200)
second = first + [{"role": "assistant", "content": r1["text"]},
                  {"role": "user", "content": filler[:1500] + "\nWhat is the secret word? Answer with the word only."}]
warm = a.chat(second, 200)
a.slots = slots()
cold = a.chat(second, 200)
for name, r in (("first", r1), ("warm", warm), ("cold", cold)):
    print(name, repr(r["text"]), r["metrics"])
assert warm["metrics"]["reused_input_tokens"] > 0 and warm["metrics"]["reused_input_tokens"] % chunk.size, "the cached prefix should be unaligned"
assert "MARIGOLD" in warm["text"] and warm["text"] == cold["text"]
print("MULTI OK")
