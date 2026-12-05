"""CPU 오라클(컴파일·NPU 없음): HF 전체 forward ↔ 마이크로 청크(64, 상태 이어받기) ↔ FHA 한 토큰 분해(짧은 길이만)."""
import sys, json, time, torch
sys.path.insert(0, "/work/julia2/chunk"); sys.path.insert(0, "/work/julia2/fhaport")
torch.set_num_threads(16)
import julia2_fha as J, microchunk as M
model = J.build_model(torch.float32)
g = torch.Generator().manual_seed(1)
res = {}
def cos(a, b): return float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), 0))
lens = [int(x) for x in sys.argv[2].split(",")]
for n in lens:
    ids = torch.randint(1000, 50000, (n,), generator=g).tolist()
    r = {}
    with torch.inference_mode():
        t = time.time(); hf = model(torch.tensor([ids])).logits[0, -1]; r["hf_s"] = time.time() - t
        t = time.time(); st = M.new_states(model); x, p = M.run(model, ids, st, 0, 64); lc = M.logits(model, x); r["chunk_s"] = time.time() - t
        r["chunk_vs_hf"] = {"cos": cos(lc, hf), "maxabs": float((lc - hf).abs().max()), "top1": int(lc.argmax()) == int(hf.argmax())}
        # 청크 크기 의존성(상태 이어받기 정확성): 32/17 청크도
        st = M.new_states(model); x, p = M.run(model, ids, st, 0, 17); l17 = M.logits(model, x)
        r["chunk17_vs_hf"] = {"cos": cos(l17, hf), "top1": int(l17.argmax()) == int(hf.argmax())}
        # 분기: 앞 n-5 청크 처리 후 나머지 5토큰을 한 토큰씩(C=1) 이어받기 = 순차 경로로 대체되는 구간
        k = n - n % 64 if n % 64 else n - 5
        st = M.new_states(model); x, p = M.run(model, ids[:k], st, 0, 64); x, p = M.run(model, ids[k:], st, p, 1); lm = M.logits(model, x)
        r["chunk+sequential_tail_vs_hf"] = {"tail": n - k, "cos": cos(lm, hf), "top1": int(lm.argmax()) == int(hf.argmax())}
    res[n] = r; print(n, json.dumps(r), flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
