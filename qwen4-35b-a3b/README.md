# Qwen4-35B-A3B → Furiosa RNGD 한 장

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)(리비전 `849378c8db0d4537b7c6731738147378729d8920`, Apache-2.0)의
**텍스트 생성**을 RNGD 한 장에서 실행하는 이식 소스입니다. 비전과 MTP는 포함하지 않습니다.

노하우와, 작업 중 지키지 못한 원칙·틀리게 말한 것은 [LESSONS.md](LESSONS.md)에 모았습니다.

게시본: [`softandsweet/qwen4-35b-a3b-ctx96k-rngd-fxbx`](https://huggingface.co/softandsweet/qwen4-35b-a3b-ctx96k-rngd-fxbx) 릴리스 `ctx96k-0.1`
(패키지 SHA256 `c554f813c97d37ab81fb129492e12f1bb58b0982a97cf06a49b9209dce234608`, fxbx 0.10.11 이상) · [FuryAwesome](https://smallstep-zzz.github.io/furyawesome/) 텍스트

```bash
python -m venv fury && source fury/bin/activate
python -m pip install --upgrade fxbx
fxbx run Qwen/Qwen4-35B-A3B --sample
```

## 구성
| 부분 | 방식 |
|---|---|
| 전문가(MoE) | 40층 모두 int8(채널별). 그래프 안에서 top-8을 고르고 그 전문가 행만 읽습니다 |
| 어텐션·선형 어텐션 투영, lm_head | int8 가중치, bf16 활성값 |
| 풀 어텐션 KV(10층) | FP8(e4m3)+헤드별 스케일, 32768토큰 청크 3개 = 98304 |
| 선형 어텐션(30층) | 한 토큰씩 순환 상태 갱신 |
| 호스트 | 토큰 임베딩, n-gram 해시·행 조회, PLE(1번 층), argmax |
| n-gram 표 41 GB | 패키지에 넣지 않고 첫 실행에 원본 저장소에서 받습니다(리비전·SHA-256 고정) |

층 종류마다 PyTorch 모듈 하나를 SDK가 컴파일하고, 층별 가중치를 갈아 끼웁니다. 모델 식은 `qwen4_port.py`에 다시 썼습니다.
FuryNo5의 `build_whole`이나 재작성 규칙을 통한 이식이 아닙니다([LESSONS.md](LESSONS.md) 참고).

## 측정 (RNGD 한 장, furiosa-torch 2026.4.0)
| 항목 | 값 |
|---|---|
| 원본 모델(bf16, CPU) 다음 토큰 NLL / 1순위 적중 | 0.8812 / 81.4% |
| 이 팩 NLL / 1순위 적중 | 0.8659 / 81.9% |
| 원본과 1순위 일치 / 평균 KL | 97.2% / 0.0197 |
| 생성 속도 (ctx96k-0.3, 2026-12-16 측정) | 짧은 대화 토큰당 약 14.5 ms, 3,500토큰 문맥 약 20 ms(ctx96k-0.2는 약 18 ms, 41 ms, 자세한 내용은 [DECODE_SPEED.md](DECODE_SPEED.md)) |
| 프롬프트 처리 | 32토큰씩(청크 prefill). 새 3,527토큰 프롬프트 첫 처리 약 16 s(ctx96k-0.1은 약 92 s). 표는 [CHUNK_PREFILL.md](CHUNK_PREFILL.md) |
| 같은 프롬프트 재요청(2143토큰) | 39.1 s → 0.24 s(접두 상태 재사용) |

정확도는 짧은 글 6개(393위치)에서 잰 것입니다. 긴 문맥에서 원본과의 수치 비교는 하지 않았습니다.

### 길이 한도 (`fxbx serve`)
| 요청 | 결과 | 시험한 빌드 |
|---|---|---|
| 프롬프트 97,998 + 생성 한도 300 | 200, 앞부분의 값(7391)을 정답으로 냄. 4,363초(프롬프트 토큰당 약 44.5 ms) | 직전 빌드, fxbx 0.10.10 |
| 합이 한 토큰 넘는 요청, `max_tokens`만으로 넘는 요청 | 400으로 거절(자르지 않음) | 게시본, fxbx 0.10.11 |
| 거절 뒤 같은 서버의 정상 요청 | 성공 | 게시본, fxbx 0.10.11 |

직전 빌드와 게시본은 컴파일 결과·가중치가 같고 어댑터의 입력 검사만 다릅니다. 게시본으로 최대 길이를 다시 돌리지는 않았습니다.

## 파일
| 파일 | 내용 |
|---|---|
| `qwen4_port.py` | 모델 재작성, 양자화, 층 프로그램 |
| `qwen4_engine.py` | `pack`(컴파일해 팩 저장), `run`, 실행 엔진 |
| `qwen4_daemon.py` | 요청별 상태 슬롯, 접두 상태 재사용 |
| `qwen4_adapter.py`, `qwen4_package.py` | fxbX 어댑터와 패키지 생성 |
| `qwen4_plan_all8.json` | 층별 양자화 계획 |
| `qwen4_ref.py`, `qwen4_nll.py` | 원본 모델 기준값 생성, 팩 비교 |
| `qwen4_needle.py` | 긴 문맥 앞부분 값 찾기 |
| `qwen4_cast_matrix.py` | NPU에서 되는 dtype 변환 확인 |

## 재현
필요한 것: RNGD, furiosa-torch 2026.4.0, torch 2.10.0, transformers 5.20.2, FuryNo5 체크아웃(`PYTHONPATH`, 컴파일 때만. 비공개 저장소),
fxbX, 원본 가중치를 받아 둘 NVMe 약 110 GB(`FF_SRC_CACHE`), 컴파일 메모리.

팩 빌드(서버에서 약 15분, 원본 텐서를 처음 받는 시간 제외):

```bash
LMAX=98304 KVW=fp8 FF_ATT8=1 FF_HEAD8=1 FF_QSA_SEG=1 FF_PLAN=qwen4_plan_all8.json python qwen4_engine.py pack q4pack
```

원본과 비교:

```bash
python qwen4_ref.py <tokenizer-compat 폴더> q4ref.pt
```

```bash
python qwen4_nll.py q4pack q4ref.pt
```

패키지 생성:

```bash
python qwen4_package.py q4pack <tokenizer-compat 폴더> LICENSE qwen4.fxbx
```

공유 서버에서는 컴파일을 `fury run --`으로 한 번에 하나씩 돌립니다. 경로 기본값(`/root/.cache/furyfast/...`)은 작업 서버에 맞춘 것이라 환경 변수로 바꿉니다.
게시한 패키지는 팩을 다시 컴파일하지 않고 이 소스로 묶은 것입니다.
정리한 `pack` 단계로 팩 전체를 처음부터 다시 빌드해 보지는 않았습니다.
