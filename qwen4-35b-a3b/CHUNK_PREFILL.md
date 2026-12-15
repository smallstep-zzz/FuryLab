# Qwen4-35B-A3B 청크 prefill (ctx96k-0.2)

프롬프트를 토큰 하나씩이 아니라 32개씩 넣는다(MoE는 8개씩). 단일 토큰 경로는 그대로이고, 청크에 안 맞는 앞뒤 토큰과 생성에 쓴다.

## 측정 (npu1, 마지막 토큰 logit을 기존 방식과 비교)

| 프롬프트 토큰 | 기존 | 청크 32 | 배수 | KL | 1순위 |
|---:|---:|---:|---:|---:|---|
| 512 | 8.5 s | 2.6 s | 3.3 | 0.00000 | 동일 |
| 1,600 | 26.1 s | 7.4 s | 3.5 | 0.00000 | 동일 |
| 4,096 | 115.5 s | 21.6 s | 5.3 | 0.00000 | 동일 |
| 34,000 | 1326.5 s | 175.8 s | 7.5 | 0.00000 | 동일 |

n-gram 표는 로컬 원본 파일에서 읽었다. 생성 속도는 바뀌지 않았다.

## 파일

- `qwen4_chunk.py`: 청크 연산 모듈. `python qwen4_chunk.py`는 CPU에서 단일 토큰 모듈과 비교.
- `qwen4_chunk_engine.py`: `build PACK 40`이 `PACK/chunk/`를 만든다(약 12분). 가중치는 기존 팩의 장치 텐서를 같이 쓴다(추가 0 MiB).
- 바꾼 파일: `qwen4_engine.py`(dev_args), `qwen4_daemon.py`(청크 경로), `qwen4_port.py`(furyno5 import, n-gram 파일 핸들 재사용), `qwen4_adapter.py`(API 옵션), `qwen4_package.py`.

## 겪은 문제

- 선형 어텐션 점화식을 `(I+M)(I+M^2)(I+M^4)...`로 풀면 bf16에서 상태가 10^33까지 폭주했다(비슷한 key가 반복되는 긴 프롬프트, 출력은 `!!!!`). CPU fp32 비교와 짧은 NPU 비교는 통과하므로 `check_stability()`(반복 key, bf16)를 넣었다. 지금은 블록 크기를 두 배씩 키워 역행렬을 만든다.
- 단위행렬·2차원 상수를 bmm에 넣으면 "all axis tags should be unique"로 컴파일 실패. 2x2 블록은 `I - A`에서 시작하고 마스크는 [1, c, c].
- 예시 입력에 같은 텐서 객체를 두 번 넘기면 인자가 하나로 묶인다.
- KV 3조각 병합, QSA 점수+마스크를 한 그래프로 만들면 컴파일 메모리 폭발이나 lowering 실패. QSA top-k는 호스트(numpy).

## OpenAI API

`fxbx serve` + 수정 런타임(fxbx 0.10.22)에서 확인: 스트리밍, usage, finish_reason, stop, reasoning_content,
도구 호출(스트리밍 포함)과 도구 결과 턴, temperature/top_p/top_k/seed, reasoning_effort, developer 역할, 텍스트 parts, 잘못된 값 400.
공식 `openai` 파이썬 클라이언트로도 확인.

지원하지 않음: n>1, penalties, logprobs, logit_bias, response_format(JSON 모드), 이미지·음성 입력, tool_choice required/지정,
`/v1/completions`, `/v1/embeddings`, 동시 요청 처리.

이전 런타임(0.10.21)에서도 새 패키지는 동작하지만 늘어난 API 기능은 없고 prefill만 빨라진다.

## 가중치 분리 패키지 (ctx96k-0.2)

`.fxbx`(34 MB)에는 컴파일 프로그램, 토크나이저, 파이썬 코드만 있다. 가중치는 첫 실행에 원본 저장소의 고정 리비전에서 받아
`qwen4_weights.py`가 CPU에서 한 번 변환한다(팩 빌드 코드를 컴파일 없이 다시 실행).

- `python qwen4_weights.py derive PACK qwen4_plan_all8.json`: 팩의 모든 텐서가 원본에서 바이트 단위로 재생성됨을 확인하고 `PACK/recipe.json`을 쓴다.
- 실행 때도 텐서마다 해시를 대조하고, 다르면 멈춘다.
- 첫 실행: 원본 약 114 GB 다운로드, 변환 결과 약 34 GB(`QWEN4_WEIGHTS_DIR`로 위치 변경). 측정한 첫 적재는 약 20분(n-gram 파일 약 42 GB는 이미 받은 상태).

## 같은 조건 재측정 (2026-12-15, npu1, fxbx 0.10.24, 공식 `openai` 클라이언트, 요청당 한 번)

| 항목 | ctx96k-0.1 | ctx96k-0.2 |
|---|---:|---:|
| 생성, 짧은 대화(토큰당) | 약 20 ms | 약 18 ms |
| 생성, 3,527토큰 문맥(토큰당) | 약 44 ms | 약 41 ms |
| 새 3,527토큰 프롬프트 첫 처리 | 약 92 s | 약 16 s |
| 같은 프롬프트 재요청 | 4.4 s | 6.1 s(출력이 142토큰으로 더 김) |

생성 속도는 거의 같다. 빨라진 것은 프롬프트를 읽는 부분이다. 사이트·카탈로그에 한때 적었던 "생성 토큰당 약 20 ms"는 이전 릴리스보다 빨라졌다는 뜻이 아니다.

## 서빙 시작 시간

- fxbx 0.10.22 이하: 시작할 때마다 원본 34개 파일(105.8 GiB)의 SHA-256을 한 줄로 계산했다(94 s). 이어서 가중치 적재 약 27 s, 합계 약 112 s.
- fxbx 0.10.24: 해시를 스레드로 나눠 7 s. 서빙 시작부터 `NPU package ready`까지 약 22 s(캐시된 가중치).
- 남은 적재 시간은 레이어 파일을 읽은 뒤 장치로 올리는 일이 순서대로 이어지는 부분(미착수: 다음 레이어 미리 읽기).
- fxbx 0.10.23: `fxbx serve`가 적재 중·완료·실패를 터미널에도 출력한다(전에는 웹 화면에만 표시).

## OpenAI API 점검 (2026-12-15, `openai` 파이썬 클라이언트, `tests/openai_check.py`)

정상: `models.list`, 기본 호출(`content`와 `reasoning_content`, usage), `max_tokens` 생략과 `max_completion_tokens`, 스트리밍 + `include_usage`,
`stop`, `temperature`·`seed`, 도구 호출과 도구 결과 턴, system + 멀티턴, 텍스트 parts.
400으로 거절(이유를 메시지에 담음): `n>1`, `response_format`, `logprobs`, 요청한 모델 이름이 적재된 모델과 다름, 빈 `messages`, 이미지 입력, `images.generate`.
404: `/v1/completions`, `/v1/embeddings`. 0.10.24까지 `models.retrieve`도 404였고, 이후 수정(`/v1/models/{id}`).

## 웹 화면(플레이그라운드)에서 답변칸이 비던 문제

OpenAI 응답을 못 읽은 것이 아니다. 입력칸의 "최대 생성 토큰"이 32로 채워져 있어 추론 과정(`reasoning`)만으로 32토큰이 끝나면
`text`가 빈 문자열이 되고, 화면은 `text`만 보여 줘서 결과창이 비었다(응답 JSON에는 `reasoning`이 있고 `finish_reason`은 `length`).
수정: 자체 한도를 정하는 패키지(`auto_max_tokens`)는 기본값을 4096으로 하고, 답이 비면 이유와 추론 내용을 보여 준다.
