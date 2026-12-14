import json
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8137/v1", api_key="unused")
model = c.models.list().data[0].id
r = c.chat.completions.create(model=model, messages=[{"role": "user", "content": "What is 3*7? Number only."}])
print("plain:", repr(r.choices[0].message.content), r.choices[0].finish_reason, r.usage.total_tokens)
s = c.chat.completions.create(model=model, messages=[{"role": "user", "content": "Say hello in five words."}], stream=True, stream_options={"include_usage": True}, extra_body={"reasoning_effort": "off"})
chunks = list(s)
print("stream:", len(chunks), repr("".join(ch.choices[0].delta.content or "" for ch in chunks if ch.choices)), chunks[-1].usage.completion_tokens)
tools = [{"type": "function", "function": {"name": "add", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}}]
msgs = [{"role": "user", "content": "Use the add tool to add 17 and 25."}]
r = c.chat.completions.create(model=model, messages=msgs, tools=tools)
call = r.choices[0].message.tool_calls[0]
print("tool:", call.function.name, call.function.arguments, r.choices[0].finish_reason)
msgs += [r.choices[0].message.model_dump(exclude_none=True), {"role": "tool", "tool_call_id": call.id, "content": "42"}]
r = c.chat.completions.create(model=model, messages=msgs, tools=tools)
print("after tool:", repr(r.choices[0].message.content))
assert "42" in r.choices[0].message.content
print("SDK OK")
