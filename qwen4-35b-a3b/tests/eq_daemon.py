"""chat through the real adapter classes on the NPU, with and without chunk prefill: eq_daemon.py PACK N"""
import sys, time, json
sys.path[:0] = [__file__.rsplit("/", 1)[0], __file__.rsplit("/", 2)[0]]
import torch, numpy as np, qwen4_engine as E, qwen4_chunk_engine as CE, qwen4_daemon as D, qwen4_adapter as A, qwen4_port as P
from transformers import AutoTokenizer
import ngram_local; ngram_local.use()
pack, n = sys.argv[1], int(sys.argv[2])
eng = E.Engine(pack)
tok = AutoTokenizer.from_pretrained("/root/.cache/furyfast/q4hf")
a = A.Adapter.__new__(A.Adapter); a.tokenizer = tok; a.requests = 0
a.slots = D.Slots(eng, 1); chunk = CE.Chunked(eng)
filler = " ".join(f"Item {i}: the {['red','blue','green','old','small'][i % 5]} {['fox','house','river','engine','violin'][(i * 7) % 5]} costs {i * 37 % 911} dollars." for i in range(max(1, n // 14)))
msgs = [{"role": "user", "content": "Remember the code word: PINEAPPLE-42.\n" + filler + "\nWhat was the code word? Answer with the code word only."}]
for name, c in (("chunk", chunk), ("single", None)):
    if name == "single" and len(sys.argv) > 3: break
    a.slots = D.Slots(eng, 1); a.slots.chunk = c
    seen = []
    t = time.time(); r = a.chat(msgs, 300, on_token=lambda d: seen.append(d)); dt = time.time() - t
    m = r["metrics"]
    print(f"{name}: prompt {m['prompt_tokens']} prefill {m['prefill_seconds']}s ({m['prefill_seconds'] / m['prompt_tokens'] * 1000:.2f} ms/tok) decode {m['output_tokens']} in {m['decode_seconds']}s")
    print(f"{name}: text={r['text']!r} finish={r['finish_reason']} stream_chunks={len(seen)} stream_matches={''.join(d.get('content','') for d in seen) == r['text']}")
    print(f"{name}: reasoning={r['reasoning'][:200]!r}")
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}]
a.slots = D.Slots(eng, 1); a.slots.chunk = chunk
r = a.chat([{"role": "user", "content": "What is the weather in Seoul for the next 3 days? Use the tool."}], 400, tools=tools)
print("tools:", json.dumps(r.get("tool_calls"), ensure_ascii=False), "text:", repr(r["text"][:200]))
m2 = [{"role": "user", "content": "What is the weather in Seoul? Use the tool."}, {"role": "assistant", "content": "", "tool_calls": r.get("tool_calls") or []}, {"role": "tool", "content": "sunny, 3 C", "tool_call_id": (r.get("tool_calls") or [{"id": "x"}])[0]["id"]}]
r = a.chat(m2, 300, tools=tools, reasoning_effort="off"); print("after tool:", repr(r["text"][:200]), "reasoning:", repr(r["reasoning"][:80]))
r = a.chat([{"role": "user", "content": "Name one fruit."}], 40, temperature=1.0, top_p=0.9, seed=1, reasoning_effort="off")
r2 = a.chat([{"role": "user", "content": "Name one fruit."}], 40, temperature=1.0, top_p=0.9, seed=1, reasoning_effort="off")
print("sampled:", repr(r["text"]), "reproducible:", r["text"] == r2["text"])
r = a.chat([{"role": "user", "content": "한국의 수도는 어디야? 한 문장으로."}], 200, reasoning_effort="low"); print("korean:", repr(r["text"]), r["metrics"])
