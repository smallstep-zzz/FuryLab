"""OpenAI-compatible checks against a running `fxbx serve`: http_test.py PORT"""
import json, sys, time, urllib.error, urllib.request

base = f"http://127.0.0.1:{sys.argv[1]}"


def call(body, path="/v1/chat/completions"):
    request = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.loads(response.read())


def stream(body):
    request = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(dict(body, stream=True)).encode(), headers={"Content-Type": "application/json"})
    chunks, started, first = [], time.time(), None
    with urllib.request.urlopen(request, timeout=900) as response:
        assert response.headers["Content-Type"].startswith("text/event-stream")
        for line in response:
            if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                chunks.append(json.loads(line[6:]))
                first = first or time.time() - started
    return chunks, first, time.time() - started


def user(text):
    return [{"role": "user", "content": text}]


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name, detail, flush=True)
    failures.extend([] if ok else [name])


failures = []
models = json.loads(urllib.request.urlopen(base + "/v1/models").read())
model = models["data"][0]["id"]
check("models", models["loaded"] and model, f"{model} context {models['context_limit']}")

r = call({"model": model, "messages": user("What is 2+2? Reply briefly.")})
m = r["choices"][0]["message"]
check("plain (no max_tokens)", "4" in m["content"] and r["choices"][0]["finish_reason"] == "stop" and r["usage"]["total_tokens"] > 0, repr(m["content"])[:80])
check("reasoning_content", bool(m.get("reasoning_content")))

r = call({"messages": user("Count from 1 to 50."), "max_tokens": 8, "reasoning_effort": "off"})
check("length limit", r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 8, repr(r["choices"][0]["message"]["content"]))

r = call({"messages": user("Count from 1 to 20, comma separated."), "stop": ["5"], "reasoning_effort": "off"})
check("stop string", "5" not in r["choices"][0]["message"]["content"] and r["choices"][0]["finish_reason"] == "stop", repr(r["choices"][0]["message"]["content"]))

chunks, first, total = stream({"messages": user("Explain in three sentences why the sky is blue."), "stream_options": {"include_usage": True}})
content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
check("streaming", len(chunks) > 10 and content and chunks[-1]["usage"]["completion_tokens"] > 0 and first < total / 2,
      f"{len(chunks)} chunks, first {first:.2f}s of {total:.2f}s")

tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
question = user("What is the weather in Seoul right now? Use the tool.")
r = call({"messages": question, "tools": tools, "tool_choice": "auto"})
choice = r["choices"][0]
calls = choice["message"].get("tool_calls") or []
check("tool call", choice["finish_reason"] == "tool_calls" and calls and json.loads(calls[0]["function"]["arguments"]).get("city") == "Seoul", json.dumps(calls)[:160])
follow = question + [choice["message"], {"role": "tool", "tool_call_id": calls[0]["id"], "content": "snow, -4 C"}]
r = call({"messages": follow, "tools": tools})
check("tool result turn", "-4" in (r["choices"][0]["message"]["content"] or "").replace("−", "-"), repr(r["choices"][0]["message"]["content"])[:120])
chunks, _, _ = stream({"messages": question, "tools": tools})
deltas = [c["choices"][0]["delta"] for c in chunks]
check("streamed tool call", any(d.get("tool_calls") for d in deltas) and chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
      and "<function" not in "".join(d.get("content", "") for d in deltas))

body = {"messages": user("Invent a short name for a cat."), "temperature": 1.0, "top_p": 0.9, "seed": 7, "reasoning_effort": "off", "max_tokens": 30}
a, b = call(body)["choices"][0]["message"]["content"], call(body)["choices"][0]["message"]["content"]
check("sampling with seed", a and a == b, repr(a)[:60])

r = call({"messages": [{"role": "developer", "content": "Always answer in Korean."}, {"role": "user", "content": [{"type": "text", "text": "Which city is the capital of Japan?"}]}]})
check("developer role and text parts", "도쿄" in r["choices"][0]["message"]["content"], repr(r["choices"][0]["message"]["content"])[:80])

filler = " ".join(f"Entry {i}: locker {i * 13 % 997} holds a {['map', 'coin', 'key', 'letter', 'ring'][i % 5]}." for i in range(900))
long = user("The secret word is MARIGOLD.\n" + filler + "\nWhat is the secret word? Answer with the word only.")
started = time.time()
r = call({"messages": long})
check("long prompt", "MARIGOLD" in r["choices"][0]["message"]["content"], f"{r['usage']['prompt_tokens']} tokens in {time.time() - started:.1f}s, metrics {r['fxbex']['metrics']}")

for name, bad in (("n=2", {"n": 2}), ("unknown option", {"best_of": 2}), ("forced tool", {"tools": tools, "tool_choice": "required"}), ("bad temperature", {"temperature": 9})):
    try:
        call(dict(messages=user("hi"), **bad))
        check("reject " + name, False, "accepted")
    except urllib.error.HTTPError as error:
        check("reject " + name, error.code == 400, json.loads(error.read())["error"].get("message", "")[:100])
r = call({"messages": user("Say OK."), "reasoning_effort": "off"})
check("server alive after errors", bool(r["choices"][0]["message"]["content"]))
print("FAILED:" if failures else "HTTP OK", ", ".join(failures))
