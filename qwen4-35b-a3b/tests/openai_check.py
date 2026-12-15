"""OpenAI client checks against a running `fxbx serve` (FXBX_URL, default http://127.0.0.1:8000/v1)"""
import json, os, sys, time
from openai import OpenAI, APIStatusError
c = OpenAI(base_url=os.environ.get("FXBX_URL", "http://127.0.0.1:8000/v1"), api_key="none", timeout=600)
M = "Qwen/Qwen4-35B-A3B"
def show(label, fn):
    t = time.time()
    try:
        r = fn(); print(f"[OK ] {label} ({time.time()-t:.1f}s): {r}", flush=True)
    except APIStatusError as e:
        print(f"[ERR] {label}: HTTP {e.status_code} {json.dumps(e.body, ensure_ascii=False)[:230]}", flush=True)
    except Exception as e:
        print(f"[EXC] {label}: {type(e).__name__} {str(e)[:200]}", flush=True)
def msg(m):
    return dict(content=m.content, reasoning=getattr(m, "reasoning_content", None) or (m.model_extra or {}).get("reasoning_content"), tool_calls=[(t.function.name, t.function.arguments) for t in (m.tool_calls or [])])
Q = [{"role": "user", "content": "What is 2+2? Answer in one word."}]
show("models.list", lambda: [m.id for m in c.models.list().data])
show("models.retrieve", lambda: c.models.retrieve(M).id)
def basic():
    r = c.chat.completions.create(model=M, messages=Q)
    return dict(finish=r.choices[0].finish_reason, usage=r.usage.model_dump() if r.usage else None, **{k: (str(v)[:80] if v else v) for k, v in msg(r.choices[0].message).items()})
show("chat, no max_tokens", basic)
def small():
    r = c.chat.completions.create(model=M, messages=Q, max_tokens=32)
    return dict(finish=r.choices[0].finish_reason, completion_tokens=r.usage.completion_tokens, **{k: (str(v)[:60] if v else v) for k, v in msg(r.choices[0].message).items()})
show("chat, max_tokens=32 (thinking fills it)", small)
show("chat, max_completion_tokens=400", lambda: (lambda r: dict(finish=r.choices[0].finish_reason, content=r.choices[0].message.content, toks=r.usage.completion_tokens))(c.chat.completions.create(model=M, messages=Q, max_completion_tokens=400)))
def stream():
    parts, reasoning, usage, fin = [], [], None, None
    for ch in c.chat.completions.create(model=M, messages=Q, stream=True, stream_options={"include_usage": True}, max_tokens=600):
        if ch.usage: usage = ch.usage.completion_tokens
        if ch.choices:
            d = ch.choices[0].delta; fin = ch.choices[0].finish_reason or fin
            if d.content: parts.append(d.content)
            r = getattr(d, "reasoning_content", None) or (d.model_extra or {}).get("reasoning_content")
            if r: reasoning.append(r)
    return dict(content="".join(parts)[:80], reasoning_chars=len("".join(reasoning)), usage_tokens=usage, finish=fin)
show("stream + include_usage", stream)
show("stop sequence", lambda: (lambda r: dict(content=r.choices[0].message.content, finish=r.choices[0].finish_reason))(c.chat.completions.create(model=M, messages=[{"role":"user","content":"Count from 1 to 10 separated by commas, nothing else."}], stop=["5"], max_tokens=600)))
show("seed+temperature", lambda: [c.chat.completions.create(model=M, messages=[{"role":"user","content":"Name a color in one word."}], temperature=0.8, seed=7, max_tokens=500).choices[0].message.content for _ in range(2)])
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
def tools():
    r = c.chat.completions.create(model=M, messages=[{"role": "user", "content": "What's the weather in Seoul? Use the tool."}], tools=TOOLS, max_tokens=800)
    ch = r.choices[0]; return dict(finish=ch.finish_reason, tool_calls=msg(ch.message)["tool_calls"], content=(ch.message.content or "")[:60])
show("tools (auto)", tools)
def tool_round():
    first = c.chat.completions.create(model=M, messages=[{"role": "user", "content": "What's the weather in Seoul? Use the tool."}], tools=TOOLS, max_tokens=800).choices[0].message
    tc = first.tool_calls[0]
    r = c.chat.completions.create(model=M, tools=TOOLS, max_tokens=800, messages=[{"role": "user", "content": "What's the weather in Seoul? Use the tool."},
        {"role": "assistant", "content": first.content or "", "tool_calls": [{"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}]},
        {"role": "tool", "tool_call_id": tc.id, "content": "Sunny, 21C"}])
    return (r.choices[0].message.content or "")[:150]
show("tool result round trip", tool_round)
show("system + multi-turn", lambda: c.chat.completions.create(model=M, max_tokens=500, messages=[{"role":"system","content":"Answer in Korean."},{"role":"user","content":"Hi"},{"role":"assistant","content":"안녕하세요"},{"role":"user","content":"Say thanks in one short sentence."}]).choices[0].message.content)
show("n=2", lambda: len(c.chat.completions.create(model=M, messages=Q, n=2, max_tokens=300).choices))
show("response_format json_object", lambda: c.chat.completions.create(model=M, messages=[{"role":"user","content":"Reply with a JSON object with key a=1."}], response_format={"type":"json_object"}, max_tokens=600).choices[0].message.content)
show("logprobs", lambda: c.chat.completions.create(model=M, messages=Q, logprobs=True, max_tokens=300).choices[0].logprobs is not None)
show("wrong model name", lambda: c.chat.completions.create(model="gpt-4o", messages=Q, max_tokens=300).model)
show("empty messages (error format)", lambda: c.chat.completions.create(model=M, messages=[]))
show("legacy completions", lambda: c.completions.create(model=M, prompt="Hello", max_tokens=5).choices[0].text)
show("embeddings", lambda: len(c.embeddings.create(model=M, input="hi").data))
show("images", lambda: c.images.generate(model=M, prompt="cat"))
show("vision input", lambda: c.chat.completions.create(model=M, max_tokens=300, messages=[{"role":"user","content":[{"type":"text","text":"hi"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]).choices[0].message.content)
show("content as parts (text only)", lambda: c.chat.completions.create(model=M, max_tokens=500, messages=[{"role":"user","content":[{"type":"text","text":"Say hi in one word."}]}]).choices[0].message.content)
