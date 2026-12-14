"""CPU check of qwen4_adapter with the real tokenizer and a fake device: test_adapter.py TOKENIZER_DIR"""
import json, sys
sys.path[:0] = [__file__.rsplit("/", 1)[0], __file__.rsplit("/", 2)[0]]
import torch, qwen4_adapter as A
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])


class Fake:
    limit, stats = 98304, {"prefix_tokens_saved": 0}
    def __init__(self, answer): self.out = tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id]; self.i = 0
    def logits(self):
        v = torch.zeros(248320); v[self.out[self.i]] = 10; self.i += 1; return v
    def prefill(self, rid, ids): self.ids = ids; return self.logits()
    def decode(self, rid, t): return self.logits()
    def free(self, rid): pass


def run(answer, n=None, **kw):
    a = A.Adapter.__new__(A.Adapter); a.tokenizer, a.requests, a.slots = tok, 0, Fake(answer)
    seen = []
    r = a.chat([{"role": "user", "content": "hi"}], n, on_token=seen.append, **kw)
    for key, name in (("text", "content"), ("reasoning", "reasoning_content")):
        assert "".join(d.get(name, "") for d in seen) == r[key], (name, seen, r)
    return r


r = run("thinking about it\n</think>\n\n서울은 한국의 수도입니다. 🎻")
assert r["reasoning"] == "thinking about it" and r["text"] == "서울은 한국의 수도입니다. 🎻" and r["finish_reason"] == "stop" and "tool_calls" not in r, r
r = run("plain answer", reasoning_effort="off")
assert r["text"] == "plain answer" and r["reasoning"] == "", r
r = run("a b c d e f g h", n=3, enable_thinking=False)
assert r["finish_reason"] == "length" and r["metrics"]["output_tokens"] == 3, r
tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}]
call = "<tool_call>\n<function=get_weather>\n<parameter=city>\n123\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"
r = run("need the tool\n</think>\n\n" + call + "\n" + call, tools=tools)
assert r["text"] == "" and len(r["tool_calls"]) == 2 and json.loads(r["tool_calls"][0]["function"]["arguments"]) == {"city": "123", "days": 3}, r
r = run("x\n</think>\n\n<tool_call>\nnot a call\n</tool_call>", tools=tools)
assert r["text"] == "not a call" and "tool_calls" not in r, r
# a history with a tool call renders through the template
a = A.Adapter.__new__(A.Adapter); a.tokenizer, a.slots = tok, Fake("x")
ids = a.validate_chat_inputs([{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Seoul\"}"}}]}, {"role": "tool", "content": "sunny", "tool_call_id": "c1"}], None, tools=tools)
text = tok.decode(ids)
assert "<function=get_weather>" in text and "sunny" in text and "<tools>" in text
for bad in (dict(temperature=3), dict(tools="x")):
    try: a.validate_chat_inputs([{"role": "user", "content": "q"}], 5, **bad); raise SystemExit("accepted " + str(bad))
    except ValueError: pass
pick = a._sampler(1.0, 0.5, 0, seed=3)
v = torch.tensor([0.0, 5.0, 4.9, -5.0]); got = {pick(v) for _ in range(200)}
assert got <= {1, 2} and a._sampler(0)(v) == 1, got
print("ADAPTER OK")
