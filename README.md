# FuryLab

Furiosa RNGD NPU로 모델을 이식하면서 만든 **재현 가능한 포팅 소스와 실험 기록**을 모아 두는 저장소입니다.
게시된 실행 패키지는 [FuryAwesome](https://smallstep-zzz.github.io/furyawesome/)에서 찾고, 이 저장소에는 그 패키지를 만든 코드·설계·측정 결과를 둡니다.

| 폴더 | 모델 | 상태 | 패키지 |
|---|---|---|---|
| [`julia-2/`](julia-2/) | SupersonicLabs/Julia-2 (텍스트/JSON 결정 경로) | 긴 텍스트판(최대 32768토큰) 게시 | [HF](https://huggingface.co/softandsweet/julia-2-bf16-long32k-rngd-fxbx) · FuryAwesome 의사결정 |
| [`qwen4-35b-a3b/`](qwen4-35b-a3b/) | Qwen/Qwen4-35B-A3B (텍스트, 최대 98304토큰) | 게시 · [노하우와 실수 기록](qwen4-35b-a3b/LESSONS.md) | [HF](https://huggingface.co/softandsweet/qwen4-35b-a3b-ctx96k-rngd-fxbx) · FuryAwesome 텍스트 |
| [`unlimited-svg/`](unlimited-svg/) | baidu/Unlimited-SVG (이미지→SVG, KV 32768, 가중치는 원본에서 받음) | 게시 | [HF](https://huggingface.co/softandsweet/baidu-unlimited-svg-rngd-fxbex) · FuryAwesome 이미지 생성 |

## 이 저장소에 없는 것
- 모델 가중치, 컴파일 결과(EDF/runnable), 실행 패키지(`.fxbx`). 패키지는 HF에서 받습니다.
- Furiosa SDK·드라이버 바이너리.
- Furiosa-Hug-Anything(FHA)·FuryNo5·fxbX의 소스. 이 코드는 그 소스를 가져다 쓰며(`/work/fha` 등으로 체크아웃), 복사하지 않았습니다.

## 라이선스
이 저장소의 코드는 Apache-2.0입니다([LICENSE](LICENSE), [NOTICE](NOTICE)). 이식한 모델은 각자의 라이선스를 따릅니다.
