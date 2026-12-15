# 추가 설치: python -m pip install openai
import json
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="fxbx")  # 로컬 서버는 키를 확인하지 않습니다
MODEL = "Qwen/Qwen4-35B-A3B"
question = [{"role": "user", "content": "KTX로 서울에서 부산까지 얼마나 걸려? 한 문장으로 답해줘."}]

# 1) 기본 호출: 답은 content, 추론 과정은 reasoning_content에 따로 담겨 옵니다.
reply = client.chat.completions.create(model=MODEL, messages=question)
message = reply.choices[0].message
print("추론:", getattr(message, "reasoning_content", None))
print("답변:", message.content)
print("토큰:", reply.usage.prompt_tokens, "+", reply.usage.completion_tokens)

# 2) 스트리밍: 생각하는 동안은 reasoning_content, 답을 쓰는 동안은 content가 도착합니다.
stream = client.chat.completions.create(model=MODEL, messages=question, stream=True,
                                        stream_options={"include_usage": True})
answering = False
for chunk in stream:
    if not chunk.choices:
        continue
    delta = chunk.choices[0].delta
    if delta.content and not answering:
        answering = True
        print("\n[답변]")
    print(getattr(delta, "reasoning_content", None) or delta.content or "", end="", flush=True)
print()

# 3) 도구 호출: 모델이 함수를 고르면 결과를 tool 메시지로 돌려보내 최종 답을 받습니다.
tools = [{"type": "function", "function": {
    "name": "get_weather", "description": "도시의 현재 날씨를 알려줍니다",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
messages = [{"role": "user", "content": "서울 날씨 알려줘. 도구를 사용해."}]
first = client.chat.completions.create(model=MODEL, messages=messages, tools=tools).choices[0]
if first.finish_reason == "tool_calls":
    call = first.message.tool_calls[0]
    print("호출:", call.function.name, json.loads(call.function.arguments))
    messages += [first.message.model_dump(exclude_none=True),
                 {"role": "tool", "tool_call_id": call.id, "content": "맑음, 21도"}]
    print(client.chat.completions.create(model=MODEL, messages=messages, tools=tools).choices[0].message.content)

# 4) 샘플링과 멀티턴: temperature·top_p·seed를 지정할 수 있고, 이전 대화를 messages에 이어 붙이면 됩니다.
messages = [{"role": "system", "content": "항상 한국어로 짧게 답하세요."}] + question
answer = client.chat.completions.create(model=MODEL, messages=messages, temperature=0.7, top_p=0.9, seed=1)
messages += [{"role": "assistant", "content": answer.choices[0].message.content},
             {"role": "user", "content": "돌아오는 편은?"}]
print(client.chat.completions.create(model=MODEL, messages=messages).choices[0].message.content)
