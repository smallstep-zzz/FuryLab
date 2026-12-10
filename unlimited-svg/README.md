# Unlimited-SVG → Furiosa RNGD

[baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG)(리비전 `b639846504cd82058351bd2db65da17c4a848b6c`, MIT)를 RNGD 한 장에서 돌리는 포팅 소스입니다.
이미지를 넣으면 그 이미지를 다시 그리는 SVG 코드를 생성합니다.

게시본: [`softandsweet/baidu-unlimited-svg-rngd-fxbex`](https://huggingface.co/softandsweet/baidu-unlimited-svg-rngd-fxbex) 릴리스 `2026.4.0-bf16-1024-kv32k-fxbx1`
(패키지 SHA256 `aa646658f8b66a12001aaf0afb19d33251837d8a569b081162d7c59b0156addc`, 약 12.4GB, 가중치 포함).

```bash
python -m venv fury && source fury/bin/activate
python -m pip install --upgrade fxbx
fxbx run Unlimited-SVG --sample
```

## 구조
DeepSeek-VL2 계열 비전(SAM ViT-B + CLIP-L + projector) + DeepSeek-V2 MoE LM(12층, hidden 1280, 64전문가 top-6 + 공유 2, 층 0은 dense MLP).
전부 BF16, 이미지는 1024×1024 전역 뷰 하나(crop 없음), 프롬프트 `<image> SVG:` 고정, greedy.

| 부분 | 컴파일 단위 | 비고 |
|---|---|---|
| SAM | 8 | `[embed+w0+w1][g2][w3+w4][g5][w6+w7][g8][w9+w10][g11+neck]`. 전역 블록의 상대위치 편향을 q·k에 접고(`unmasked_attn.py`), 창 블록은 84로 채워 6×6창 |
| CLIP+projector | 1 | 통컴파일 |
| LM prefill | 12 (1층씩) | 프롬프트 512행 안에서만 어텐션, 새 k/v만 출력. MoE는 전문가 전부 계산 + top-6 계단 마스크 |
| LM decode | 6 (2층씩) | KV 32,768을 입력·출력, MoE는 고른 6개를 gather |

호스트는 이미지 채움·정규화, 토큰화, 임베딩 조회, 이미지 행 배치(행마다 newline, 끝에 view separator), rotary 표, 마스크, argmax를 맡습니다.
패키지는 단위별 SDK Runnable을 fxbX `runnable-dag-v1` 4개(sam·clip·prefill·decode)로 묶고, 동봉 어댑터(`src/pkg_adapter.py`)가 잇습니다.

## 재현 순서 (`src/`)
1. `record_1024.py`, `record_lm.py`: 레이어 호출 기록 → FuryFast 쪼개기 계획(`settings/split_plan_*.json`).
2. `build_sam_blocks.py`(SAM 8단위), `build_two_1024.py clip`(CLIP+proj): FuryNo5 `capture_stage` + `run_adaptive`, 100GiB 상한.
3. `lm_static.py`(정적 LM 형태), `check_lm_static.py`(CPU에서 HF와 12토큰 일치 확인), `build_lm.py decode|prefill OUT 32768 512 SIZES`.
4. `verify_vision_npu.py`, `verify_decode_npu.py`, `e2e_npu.py`: `npu_bundle.py`로 번들을 재컴파일 없이(replay) NPU 실행. `e2e_cpu_ref.py`는 원본 HF CPU 기준.
5. `to_dag.py BUNDLE OUT NAME`(번들 → runnable DAG), `check_dag.py`(원본 번들과 비트 단위 비교), `build_package.py WORK VERSION`(fxbx 조립).

원본 스냅샷 위치는 `UNLIMITED_SVG_DIR` 환경변수로 줍니다. 각 빌드의 메모리 상한·스레드·쪼개기 계획·환경은 `settings/*.porting_settings.json`, 게시 영수증은 `release/`에 있습니다.

## 측정 (동봉 샘플 logo.png, npu1)
- 비전 NPU: SAM 코사인 0.99994(24.8ms), CLIP+proj 0.99907(3.7ms).
- decode 한 단계: CPU 기준 대비 로짓 코사인 0.99995, 다음 토큰 일치.
- `fxbx serve` HTTP: 요청당 약 26초, 2,309토큰에서 종료 토큰, 생성 토큰당 약 10.9ms. 서버 준비 약 2분 20초(다운로드 포함).
- 원본 HF(BF16 CPU, greedy)와 앞 58토큰 같음, 이후 색상 숫자 등 근소한 차이로 갈라짐. 같은 이미지에서 원본 CPU BF16은 반복에 빠져 4,096토큰 안에 끝나지 않음.

## 한계
- 검증한 이미지는 샘플 한 장. 품질 지표 없음.
- 프롬프트 276토큰, 생성 최대 32,492토큰(넘으면 거절). 게시 HF 설명·io_contract에는 278/32,490으로 적혀 있음(동작은 32,492).
- prefill·decode가 LM 가중치를 따로 담아 패키지·NPU 메모리가 약 5.5GB 큼.
- 매 토큰 KV 캐시(약 1.9GB)를 새로 출력함. 새 k/v 행만 출력하면 단위 수와 전송을 줄일 수 있음(미실험).

## 겪은 문제
[`FURYNO5_ISSUES.md`](FURYNO5_ISSUES.md)에 23건을 기록했습니다. 큰 것만:
- 비전 통째·SAM 통째는 100GiB 초과, 쪼개기 계획(행 묶음)은 이 SDK에서 오히려 memory explosion → 블록 단위로 나눔.
- LM은 3층 이상 묶으면 memory explosion(KV 전체 출력 의심) → decode 2층, prefill 1층 단위.
- `.float()`가 남기는 `_assert_tensor_metadata` 노드 때문에 작은 시험 그래프가 모두 실패해, topk→gather를 미지원으로 잘못 판단했던 적이 있음.
- 단위별 빌드가 시도마다 번들을 통째 복사해 공유 디스크를 채움 → 중간 시도 자동 정리(`prune_*.sh`).
- 번들 실행기의 재귀 클로저 순환 참조로 decode KV가 gc 때까지 남아 NPU 메모리 부족 → 반환 전에 비움.
