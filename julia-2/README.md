# Julia-2 → Furiosa RNGD

[SupersonicLabs/Julia-2](https://huggingface.co/SupersonicLabs/Julia-2)(리비전 `b3e610b47d140cc4fcbd00d7b58b86184a13bcff`, Apache-2.0, 체크포인트 상태 **DRAFT**)의
**텍스트/JSON 결정 경로**를 RNGD에서 실행하는 포팅 소스입니다. 이미지·오디오·라이브 입력은 포함하지 않습니다.
모델은 질문마다 선택지 확률(255-way 읽기 헤드 중 선택지 수만큼 softmax)을 돌려줍니다. 글을 생성하지 않습니다.

게시본: [`softandsweet/julia-2-bf16-long32k-rngd-fxbx`](https://huggingface.co/softandsweet/julia-2-bf16-long32k-rngd-fxbx) 릴리스 `long32k-0.1`
(패키지 SHA256 `d5774c16f62eea67ab2934a16ce45ab2b185e5264982c008c6058ca066cb07dd`).

```bash
python -m venv fury && source fury/bin/activate
python -m pip install --upgrade fxbx
fxbx run Julia-2 --sample
```

## 모델 구조와 접근
Qwen3.5 계열 하이브리드: 24층(선형 게이트드 델타 18, 전체 어텐션 6: 층 3·7·11·15·19·23), hidden 1024.
FHA의 qwen35 런타임은 토큰 하나씩 처리합니다(약 85 ms/토큰, CPU fp32 대비 logits cos 0.99988). 긴 프롬프트를 위해
**64토큰 마이크로 청크 prefill**을 설계해 같은 상태 객체를 순차 경로와 공유합니다.

- 64토큰 컴파일 모양 하나만 사용하고, 위치가 64 배수인 동안 청크로 처리합니다. 나머지와 마지막 토큰은 순차 `step`입니다.
- HF의 `torch_chunk_gated_delta_rule`은 NPU 컴파일이 되지 않아(`select_scatter`) Prep/TriInv/RecurS 3그래프 분해로 대체했고, 초기 상태 입력과 최종 상태 출력을 추가했습니다.
- 질문이 여러 개이면 공통 앞부분(청크 정렬)을 한 번만 계산하고 `save_prefix`/`restore_prefix`로 재사용합니다.

## 측정 (단일 RNGD, npu1, 가중치 한 벌, CPU fp32 청크 오라클 대비)
| 길이 | cos | top-1 | 청크 구간 정상 상태 시간 |
|---|---|---|---|
| 4097 | 0.99993 | 일치 | 약 6.7 s |
| 8193 | 0.99997 | 일치 | 약 11.7 s |
| 16385 | 0.99993 | 일치 | 약 24.9 s |
| 32769 | 0.99992 | 일치 | 약 60.5 s |

청크 시간은 페이지(512 슬롯) 수에 거의 선형입니다(1페이지 53 ms → 64페이지 159 ms / 64토큰). 원시 결과는 [`chunk/*.json`](chunk/)에 있습니다.
설계는 [`chunk/DESIGN.md`](chunk/DESIGN.md), FHA 승격 제안은 [`chunk/FHA_PROPOSAL.md`](chunk/FHA_PROPOSAL.md), 패키지 계획은 [`chunk/PACKAGE_PLAN.md`](chunk/PACKAGE_PLAN.md)입니다.

패키지 경로(새 프로세스, fxbx 0.10.9)에서는 적재 약 217 s(첫 실행), 짧은 요청 약 0.1~0.7 s, 8203토큰·질문 2개 약 13 s였습니다.
확률은 CPU fp32 기준과 짧은 입력에서 최대 0.0019, 8203토큰에서 최대 0.0049 차이였습니다.

## 한계 (확인하지 못한 것 포함)
- 최대 32768토큰. 넘는 입력은 **자르지 않고 거절**합니다. 32769~262144는 검증하지 않았습니다(페이지 수에 선형이면 512페이지에서 청크당 약 1 s로 추정, 미측정).
- 패키지 경로의 최장 실행 입력은 32,542토큰(HTTP, 처리만 확인, 이 길이의 기준값 대비 수치 비교는 하지 않음)입니다. 수치 비교(CPU 청크 오라클)는 8203토큰까지는 패키지 경로, 32769토큰은 청크 런타임 단독입니다.
- 읽기 헤드는 bf16입니다(원본 fp32). NPU 가중치가 두 벌(순차·청크 런타임)이며 HBM 사용량은 측정하지 않았습니다.
- 나머지 토큰과 질문 꼬리는 순차 경로(토큰당 약 85 ms, 최대 약 5 s 추가).
- `fxbx serve`는 fxbx 0.10.10부터 패키지 `context.max_tokens`를 읽어 HTTP 본문 한도가 1 MiB입니다([fxbX PR 47](https://github.com/smallstep-zzz/fxbX/pull/47)). 0.10.9 이하는 64 KiB(약 14,000토큰)입니다. 0.10.10에서 32,542토큰 요청이 HTTP 200으로 약 47 s에 처리됐고, 34,942토큰 요청은 400(절단 없음)으로 거절된 뒤 정상 요청이 성공했습니다.
- 번들한 FHA `compiler_engine` 사본에서 LICENSE 파일을 찾지 못했습니다. 이 저장소에는 그 소스가 없습니다.
- 사용한 입력은 임의 토큰과 합성 티켓뿐이며, 실제 데이터셋 정확도는 검증하지 않았습니다.

## 폴더
| 경로 | 내용 |
|---|---|
| `chunk/` | 청크 prefill 설계 문서, CPU 참조(`microchunk.py`)·오라클, 범용 qwen35 청크 런타임(`chunk_runtime.py`), 측정 스크립트와 결과 JSON |
| `fhaport/` | FHA 순차 런타임 위의 Julia-2 모델 빌더(`julia2_fha.py`)와 지연 측정 |
| `pkglong/` | 긴 텍스트판 패키지: 어댑터 `julia2_rngd_long/`, 캡처(`capture_long.py`)·조립(`julia2_long_package.py`)·수락 검사(`accept_long.py`)·긴 입력 기준(`long_ref.py`) |
| `pkgwork/` | 128토큰판(게시하지 않음, 기록용) 패키지 빌드 |
| 루트 `*.py` | 초기 NPU 이식(`julia2_npu.py`)과 확인 스크립트 |

## 재현
스크립트는 작업 루트가 `/work/julia2`라고 가정합니다. 저장소의 `julia-2/`를 그 경로에 두거나 링크하고(`ln -s "$PWD/julia-2" /work/julia2`),
FHA(`/work/fha`)·FuryNo5(`/work/furyno5`) 체크아웃, Julia-2 가중치(`/work/julia2/src`, `ref_fp32.pt` 등 기준 파일은 `accept.py` 참고)를 준비해야 합니다.
컴파일·캡처는 NPU 서버에서 `fury run --`처럼 공유 규칙을 지켜 실행하세요. 이 경로 규약은 서버 환경에 맞춘 것이라 다른 환경에서는 경로를 조정해야 합니다.
