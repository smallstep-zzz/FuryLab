# Julia-2 긴 텍스트판 게시용 패키지 계획 (계획만 — 빌드·게시 없음, 2026-12-05)

기준: 128토큰 판은 보관만(변경 금지, 게시 안 함). 구분: **[측정]** 파일 확인, **[선례]** FHA의 기존 Qwen 패키지 방식, **[추정]** 미측정, **[미확인]** 검증 전.

## 1. 지원 길이 (광고 범위)
- 검증된 길이: 입력 **최대 32768토큰**(32769토큰 입력 NPU 통과, CPU 청크 오라클 대비 cos 0.99992, top-1 일치) [측정]. 광고 `context.max_tokens = 32768`, `full_length_validated`는 "32768까지"로 명시.
- 32769~262144는 **pending(미검증)**. 어댑터는 32768 초과를 조용히 자르지 않고 명확한 오류로 거절(원본의 "앞 64+뒤"식 절단은 구현하지 않음; 절단 호환은 별도 결정).
- 처리 시간(측정, 새 프로세스 준비 제외): 4k 약 7 s, 8k 약 12 s, 16k 약 25 s, 32k 약 61 s(청크) + 나머지 토큰(<64개) 최대 약 5.4 s + 읽기 토큰 [측정]. 모델 로드 후 첫 호출 준비 약 3분(청크 약 59 s + 순차 약 110 s)이라 어댑터 init에서 워밍업해야 함 [측정, 개선 여지 미확인].
- 이전 판 한계 유지: 이미지/오디오/라이브 입력 제외, 읽기 헤드 bf16(원본 fp32), HTTP `fxbx serve` 미검증, 체크포인트 DRAFT.

## 2. 패키지 구조 변경 범위 [선례: forge_fxbex/qwen.py + portable.build_qwen_portable]
FHA의 Qwen 패키지는 (a) `tplmachine.fxb_export.capture`로 컴파일된 runnable을 기록, (b) `compiler_engine/*.py` 소스를 해시 고정해 `python/`에 번들, (c) `runtime.bundled_python` 진입점 어댑터가 모델·런타임을 만들고 `fxbex.replay`로 기록된 runnable을 재생(컴파일 호출 0)하는 방식이다. 같은 방식을 쓴다.
- 신규 빌드 스크립트(우리 쪽 `pkgwork/julia2_long_package.py`): 기존 `julia2_package.py`와 별개, 기존 128판 산출물·모듈은 건드리지 않음.
- 번들 파이썬: `compiler_engine/`(FHA 고정 해시), `julia2_long/`(신규: `chunk_runtime.py`, 코어 분해 Prep/TriInv 소스 — 지금은 `julia2_npu.py` 의존이라 필요한 클래스만 복사해 의존 제거), 어댑터 `julia2_rngd`(프롬프트 렌더·확률 변환은 128판 코드 재사용, 읽기 헤드 255).
- 가중치: safetensors 원본을 패키지 `weights/`에 포함(상류 SHA256 `c3ca206b…`), 리비전 `b3e610b4…` 고정.
- 어댑터 호출 방식: 토큰화(전체) → `n−1`개를 `64` 청크 + 정렬 전/나머지는 순차 `step` → 마지막 토큰은 순차 `step(return_logits=True)` → 255 logits에서 선택지 수만큼 softmax. `ask`(질문 분기)는 `save_prefix`(참조 저장, 복원 0.009 ms [측정]) 후 접미부 순차.
- `validate_predict_inputs`: 입력 토큰 수 > 32768 거절을 선언(예외 전파 방식은 128판과 동일).
- manifest: `context.max_tokens=32768`, `page_size=512`, `chunk=64`, `delivery.minimum_fxbex`는 테스트한 fxbx 버전(0.10.9)로.
- 기록(replay) 대상 그래프: 순차 약 25개 + 청크 약 15~18개(층 간 해시 공유) [추정 개수; 청크 컴파일은 89 s로 통과 측정됨, 순차 161 s]. 두 런타임이 가중치를 각자 올리므로 NPU 상 가중치 2벌(HBM 여유 확인 필요, 호스트 피크 5.2 GiB 측정).

## 3. FHA 런타임(fha-latest) 포함 방식 — 설치 줄은 fxbx 하나 유지
- FHA는 별도 설치하지 않고 **패키지에 소스 번들**(`python/compiler_engine/*.py`, 해시 고정 = FHA Qwen 패키지와 같은 방식). 사용자는 `python -m pip install --upgrade fxbx`만 실행.
- 어댑터가 요구하는 파이썬 의존성(transformers의 `Qwen3_5` 모델 클래스, safetensors, torch)은 선언된 어댑터 의존성으로 fxbX가 설치하는 정책(기존 128판과 동일)을 따른다. transformers 최소 버전은 `Qwen3_5ForCausalLM`을 가진 버전으로 고정해 `runtime_checks`로 확인 [미확인: 정확한 하한 버전은 빌드 때 확정].
- FHA 코드 자체는 수정하지 않는다. 승격(FHA_PROPOSAL.md)이 병합돼도 패키지는 빌드 시점의 소스를 고정 번들하므로 영향 없음. 번들 소스에 청크 모듈이 포함되는 점은 manifest에 명시(실행 가능한 파이썬 포함 = 신뢰 게시자 문구 유지).
- 위험: 번들 소스 해시 불일치 시 로드 거절(`project_sources`) — 빌드 환경과 소비 환경의 FHA 해시가 같아야 함.

## 4. 필요한 컴파일·시간·메모리
- 새 컴파일 개념: 신규 그래프는 없음(순차·청크 모두 이미 컴파일 통과). 패키지용으로는 **capture 1회**(기록용 실행; 순차+청크 그래프 전부를 한 프로세스에서 순서대로 컴파일/기록, `fury run --` 한 번, 작업 폴더 새 캐시). 예상 시간: 약 5~15분(순차 161 s + 청크 89 s + 페이지2 경로 + 모델 로드) [추정]. 메모리: 지금까지 피크 4.1~5.2 GiB [측정], 80 GiB 규칙 여유.
- 이후: 패키지 조립(수 분, 디스크 약 2~4 GB [추정]), `runtime_checks` 실행(로드 + 예제 2개, 새 프로세스 준비 약 3분씩 [측정 기반 추정]) — npu1 flock ≤5분 제한에 걸릴 수 있어 로드/예제를 분리해 실행하거나 제한 협의 필요.
- 실패 가능 지점 [미확인]: (1) capture/replay가 두 런타임(순차+청크)의 `_NPUBlock` 그래프를 한 패키지에 모두 기록·재생하는지, (2) replay 키가 청크 상태 입력(`[1,…]`)에서 일치하는지(fxbx 0.10.9 키 수정이 필요한 케이스), (3) 로드 후 첫 호출 준비 시간.

## 5. 게시 순서 (각 단계 앞에 사용자 승인 필요 항목 표시)
1. **[승인 A]** 범위 확정: 긴 텍스트판, 광고 최대 32768, 이상은 pending·거절, 읽기 헤드 bf16, 텍스트 전용, HTTP 미검증 표기, 128판 비게시.
2. 빌드(capture → 조립) — fxbx 0.10.9 설치 환경, 작업 캐시 사용, 공유 캐시 불변.
3. `forge_fxbex.runtime_checks`(실제 설치된 소비 Python, 번들 의존성 선언 포함, 예제 2개 완료·폴백/재컴파일 없음·공식 NPU 트레이스) → 통과 기록 보관.
4. **[승인 B]** 라이선스 재승인: Apache-2.0, 새 패키지 SHA256에 묶임(체크포인트 상태 DRAFT 명시), 소스 리비전·가중치 해시 확인.
5. **[승인 C]** HF 저장소 이름(제안: 기존 `softandsweet/julia-2-bf16-t128-rngd-fxbx`는 쓰지 않고 길이를 이름에서 빼는 새 이름, 사용자 지정) 및 공개 범위. 업로드는 사용자 승인 후, **HF 토큰은 제가 사용하지 않음**(서버 토큰 접근 금지 규칙) → 업로드 실행 주체를 사용자/메인 세션이 지정.
6. **[승인 D]** FuryAwesome 등록(분류 포함) + `web-usage.json` 행(`python -m forge_fxbex.web_usage`로 실제 계약에서 생성; 설치 줄 fxbx 하나) + GitHub Pages 배포 확인. 미검증 서빙(HTTP)은 pending 표기.
7. 게시 후 신규 프로세스 설치→예제 재현 확인, HF 카드·FuryAwesome 페이지 확인.
- 선행 조건: fxbx 0.10.9 PyPI 게시 완료(메인 세션 진행 중), 이 패키지는 PR 45/54 미병합 상태에 의존하지 않아야 함(0.10.9로 대체되는지 `runtime_checks`에서 확인).

## 6. 사용자 승인이 필요한 항목 요약
A 범위·광고 길이(32768, 이상 pending·거절) / B 라이선스(Apache-2.0, DRAFT 체크포인트, SHA256 묶임) / C HF 저장소 이름·공개 범위·업로드 실행 주체 / D FuryAwesome·web-usage·Pages 게시 / E 번들 실행 가능 파이썬(FHA 소스 포함) 신뢰 문구 / F 나머지 토큰·질문 접미부가 순차 경로(토큰당 85 ms)라는 성능 표기 / G 32768 초과 거절 vs 원본식 절단 선택.
