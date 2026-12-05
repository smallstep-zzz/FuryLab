# 청크 prefill FHA 승격 제안 (문서만, 2026-12-05 — FHA·FuryNo5 코드·PR 없음)

근거 코드: `chunk/chunk_runtime.py`(NPU 모듈 구성, CPU 모드 포함), `chunk/microchunk.py`(CPU 참조), `chunk/cpu_oracle.py`, `chunk/chunk_meas2.py`.
구분: **[측정]** json·exit로 확인, **[설계]** 아직 검증 전.

## 1. 측정된 사실 (Julia-2, npu1, 한 가중치 세트)
CPU fp32 청크 오라클 대비(4097은 HF 전체 forward 대비):

| 길이 | cos | maxabs | top-1 | 1·2위 격차(기준) | 청크 구간 정상 상태 시간 | 청크 중앙값/64토큰 |
|---|---|---|---|---|---|---|
| 4097 | 0.99993 | 0.0103 | 일치 | 0.0345 | 약 6.7 s | 57 ms |
| 8193 | 0.99997 | 0.0078 | 일치 | 0.0345 | 약 11.7 s | 64.5 ms |
| 16385 | 0.99993 | 0.0108 | 일치 | 0.0901 | 약 24.9 s | 83.4 ms |
| 32769 | 0.99992 | 0.0134 | 일치 | 0.0980 | 약 60.5 s | 112 ms |

(정상 상태 시간 = 청크 루프 시간 − 첫 두 청크의 컴파일·준비 59 s.) 페이지 수별 청크 시간: 1p 53 / 2p 55 / 8p 65 / 16p 77 / 32p 100 / 48p 129 / 64p 159 ms. 순차 85 ms/토큰 대비 청크는 0.9~2.5 ms/토큰.
새 프로세스는 첫 호출 준비가 청크 약 59 s + 순차 약 110 s 걸린다(캐시 있어도).

## 2. 승격 후보 7개 — 인터페이스·범위·테스트
1. **행 64 선형(`PaddedTokenLinear` 단일토큰 제한 `chunked_linear.py:57`)**
 - 제안: 청크 경로는 래퍼 없이 `nn.Linear` 행 64를 그대로 컴파일(우리 구현에서 통과). FHA 쪽 변경은 "rows≠1 입력을 거부하지 않는 옵션" 정도(`PaddedTokenLinear(..., allow_chunk=True)` 또는 래퍼 미설치 경로)로 충분.
 - 범위: `chunked_linear.py` 한 클래스·`install_chunked_linears` 인자 하나. 테스트: 행 64 입력 vs CPU 선형 cos≥0.9999 + 기존 단일토큰 회귀(85 ms 경로 불변).
2. **`QwenPagedRuntime.chunk_step(ids)`**
 - 제안: `chunk_step(token_ids: list[int]) -> None`(len==64, `position % 64 == 0`은 호출자 보장, 위반 시 ValueError), 같은 `states/position/consumed_ids`를 갱신. 나머지·정렬 전 토큰은 기존 `step`.
 - 범위: `qwen35_paged_runtime.py`에 메서드 + 청크 유닛 모듈(`qwen35_chunk.py` 신설). 테스트: 청크 N + 순차 나머지 vs 순차 전체 logits(cos, top-1), 페이지 경계(512) 통과 케이스.
3. **페이지 갱신 어텐션의 쿼리 길이 일반화**
 - 제안: `Qwen35PageUpdateAttention`/`Qwen35PageAttention`을 쿼리 길이 C 일반화(쓰기 원핫 `[S,C]`, keep `[1,1,S,1]`, 마스크 `[1,1,C,S]`), C=1에서 기존 시그니처와 수치 동일.
 - 범위: `qwen35_paged_attention.py` 두 클래스. 테스트: C=1 기존 결과 비트 동일 + C=64 vs CPU.
4. **멀티토큰 코어 `RecurrentDeltaChunk`**
 - 제안: HF `torch_chunk_gated_delta_rule`은 NPU 컴파일 불가(`select_scatter_62 Lowering Deadline Violation`, `modeling_qwen3_5.py:388`). 검증된 Prep+TriInv+RecurS(상태 입출력) 3그래프 구성으로 대체: `(q,k,v,g,beta,state)->(out,state)`, C=64 고정.
 - 범위: `recurrent_delta.py` 신규 클래스(Prep/TriInv는 Julia 쪽 `julia2_npu.py`에서 가져오므로 FHA로 옮기는 순간 이 부분이 FHA 소스에 포함돼야 함). 테스트: CPU 오라클 cos≥0.99999 + NPU 코어 단독 cos(측정: 0.999997).
5. **`TextRotary` 위치 벡터**
 - 제안: `forward(positions: Tensor[C])`, cos/sin `[1,C,rot]`. 우리는 호스트에서 fp32→모델 dtype으로 계산해 올림(NPU에서 계산하지 않음). bf16 cos/sin 오차(~2e-4)는 선택적 fp32 유지 옵션.
 - 범위: `qwen35_runtime.py::TextRotary`. 테스트: C=1 동일성, C=64 vs HF rotary.
6. **SDK size-1 축 stride (fxbX PR 45 / FuryNo5 PR 54 미병합)**
 - 상태: 청크 상태 입력 `[1,…]` 형상은 이번 컴파일·NPU 실행에서 문제 없었음 [측정: 모든 길이 rc0, 오차 정상]. 승격 조건 아님. 다만 패키지 replay 키 수정(fxbx 0.10.9)은 패키징에 필요.
7. **262144용 페이지 계층 병합**
 - 현황: 청크 시간이 페이지 수에 거의 선형(64p 159 ms). 512p면 약 1 s/청크 추정(외삽, 미측정) → 262144토큰 prefill 약 1시간 이상 [외삽]. 페이지 병합 트리 또는 큰 페이지(4096) 설계 필요. 별도 설계 문서 후, 지금 승격 대상 아님.

## 3. 타 LLM에 그대로 쓰이는 부분 / 모델별 부분
**그대로 사용(qwen35 계열, 설정에서 크기를 읽음)** — 단, 검증은 Julia-2 가중치 하나뿐:
- 선형 conv(4) 상태 이월과 explicit-tap 창, 게이트, 감쇠.
- 코어 분해(Prep/TriInv/RecurS)와 fp32 recurrent 상태 입출력.
- 페이지 KV(512) 위치 원핫 갱신, 이전 페이지 어텐션, 온라인 softmax merge.
- 64토큰 오케스트레이션, 청크+순차 나머지 전환, 공유 상태 객체, `save_prefix` 재사용.
**모델별(어댑터)**: 읽기 헤드(255-way, bias, 원본 fp32 → 현재 bf16), 프롬프트 렌더·토크나이저·선택지 수·확률 변환, 모델 가중치 로더(`julia2_fha.build_model`), 길이 정책(32768 초과 처리).
**다른 구조에서 바뀔 부분**: 전체 어텐션만 있는 모델은 선형 유닛 불필요(페이지 경로만 재사용); 헤드 수/차원이 달라도 설정에서 읽으므로 코드 변경 없음이 목표이나 미검증.

## 4. 승격 순서 제안(PR은 아직 작성하지 않음)
(a) 후보 3·5의 C=1 하위호환 변경(회귀 테스트만으로 안전) → (b) 후보 4 코어 모듈 → (c) 후보 2 `chunk_step` → (d) 후보 1은 필요 시. 각 단계는 별도 PR이 가능하며 CPU 오라클 테스트(`cpu_oracle.py`)를 FHA `tests/`로 가져간다.
