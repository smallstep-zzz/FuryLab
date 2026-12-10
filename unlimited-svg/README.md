# Unlimited-SVG → Furiosa RNGD

[baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG)(리비전 `b639846504cd82058351bd2db65da17c4a848b6c`, MIT)를 RNGD 한 장에서 돌리는 포팅 소스입니다.
이미지를 넣으면 그 이미지를 다시 그리는 SVG 코드를 생성합니다.

게시본: [`softandsweet/baidu-unlimited-svg-rngd-fxbex`](https://huggingface.co/softandsweet/baidu-unlimited-svg-rngd-fxbex) 릴리스 `2026.4.0-bf16-1024-kv32k-fxbx3`
(패키지 SHA256 `12e9d65e9bf9aead13861584cb8c666050e013c7727fb01fd5b62a58d46c1433`, 약 0.18GB). 모델 가중치는 담지 않고, 처음 적재할 때 원본 체크포인트(6.7GB)를 받습니다.
가중치를 통째로 담았던 fxbx1·fxbx2(12.4GB)는 지웠습니다.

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

**가중치.** 네 DAG가 쓰는 상수 759개 중 643개는 원본 텐서 그대로(일부는 reshape), 68개(MoE `gu`·`dn`·`sgu`)는 원본 전문가 가중치를 cat/stack한 것이고, SAM 상대위치 표 48개(93MB)만 원본에 없는 파생값입니다.
그래서 패키지에는 파생값만 넣고, 나머지는 DAG 입력 `ck/*`로 바꿨습니다. 어댑터가 `fxbex.hub.original_checkpoint`로 원본을 받아(SHA-256 확인) `host/weights_source.json` 레시피대로 만들어 NPU에 한 번 올리고 모든 단위에 넘깁니다.
prefill과 decode가 한 벌을 공유해 NPU 가중치가 약 12GB에서 6.4GB로 줄었습니다. FHA 게시 도구에서는 mixed 모드(manifest `weights.mode=packaged_with_original_checkpoint` + 루트 `original_checkpoint.json`)입니다.

## 재현 순서 (`src/`)
1. `record_1024.py`, `record_lm.py`: 레이어 호출 기록 → FuryFast 쪼개기 계획(`settings/split_plan_*.json`).
2. `build_sam_blocks.py`(SAM 8단위), `build_two_1024.py clip`(CLIP+proj): FuryNo5 `capture_stage` + `run_adaptive`, 100GiB 상한.
3. `lm_static.py`(정적 LM 형태), `check_lm_static.py`(CPU에서 HF와 12토큰 일치 확인), `build_lm.py decode|prefill OUT 32768 512 SIZES`.
4. `verify_vision_npu.py`, `verify_decode_npu.py`, `e2e_npu.py`: `npu_bundle.py`로 번들을 재컴파일 없이(replay) NPU 실행. `e2e_cpu_ref.py`는 원본 HF CPU 기준.
5. `to_dag.py BUNDLE OUT NAME`(번들 → runnable DAG), `check_dag.py`(원본 번들과 비트 단위 비교).
6. `map_weights.py CKPT DAG...`(상수와 원본 텐서 바이트 대조 → `weight_map.json`), `externalize.py SRC OUT CKPT weight_map.json`(원본에서 오는 상수를 `ck/*` 입력으로, 다시 만든 텐서를 원래 상수와 비트 대조), `build_package.py WORK VERSION`(fxbx 조립).
7. `http_check.py ID PORT`: `fxbx serve`로 정상·한도 초과·정상 요청. "모델 서빙" 줄은 적재 전에 나오므로 `/status`의 `loaded`를 기다립니다.

원본 스냅샷 위치는 `UNLIMITED_SVG_DIR` 환경변수로 줍니다. 각 빌드의 메모리 상한·스레드·쪼개기 계획·환경은 `settings/*.porting_settings.json`, 게시 영수증은 `release/`에 있습니다.

## 측정 (동봉 샘플 logo.png, npu1)
- 비전 NPU: SAM 코사인 0.99994(24.8ms), CLIP+proj 0.99907(3.7ms).
- decode 한 단계: CPU 기준 대비 로짓 코사인 0.99995, 다음 토큰 일치.
- `fxbx serve` HTTP(fxbx3): 요청당 약 26~27초, 2,309토큰에서 종료 토큰, 생성 토큰당 약 11ms. 캐시가 있으면 서버 준비 약 20초, 처음에는 원본 6.7GB 다운로드가 더해짐. fxbx1과 SVG가 글자까지 같음.
- 결과 SVG가 파싱되면 파일로 저장해 `image_path`로 돌려줌. 서빙 화면에서 그림으로 보이려면 fxbX의 SVG 표시 변경(smallstep-zzz/fxbX#57)이 필요.
- 원본 HF(BF16 CPU, greedy)와 앞 58토큰 같음, 이후 색상 숫자 등 근소한 차이로 갈라짐. 같은 이미지에서 원본 CPU BF16은 반복에 빠져 4,096토큰 안에 끝나지 않음.

## 한계
- 검증한 이미지는 샘플 한 장. 품질 지표 없음.
- 프롬프트 276토큰, 생성 최대 32,492토큰(넘으면 거절).
- 매 토큰 KV 캐시(약 1.9GB)를 새로 출력함. 새 k/v 행만 출력하면 단위 수와 전송을 줄일 수 있음(미실험).

## 겪은 문제
[`FURYNO5_ISSUES.md`](FURYNO5_ISSUES.md)에 23건을 기록했습니다. 큰 것만:
- 비전 통째·SAM 통째는 100GiB 초과, 쪼개기 계획(행 묶음)은 이 SDK에서 오히려 memory explosion → 블록 단위로 나눔.
- LM은 3층 이상 묶으면 memory explosion(KV 전체 출력 의심) → decode 2층, prefill 1층 단위.
- `.float()`가 남기는 `_assert_tensor_metadata` 노드 때문에 작은 시험 그래프가 모두 실패해, topk→gather를 미지원으로 잘못 판단했던 적이 있음.
- 단위별 빌드가 시도마다 번들을 통째 복사해 공유 디스크를 채움 → 중간 시도 자동 정리(`prune_*.sh`).
- 번들 실행기의 재귀 클로저 순환 참조로 decode KV가 gc 때까지 남아 NPU 메모리 부족 → 반환 전에 비움.
