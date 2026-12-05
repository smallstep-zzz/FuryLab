import sys, time, json, torch
sys.path.insert(0, "/work/julia2/chunk"); sys.path.insert(0, "/work/julia2/fhaport"); sys.path.insert(0, "/work/fha")
from furiosa.torch.config import cache_context
import julia2_fha as J, chunk_runtime as R
res = {}
def save(): json.dump(res, open("/work/julia2/chunk/warm.json", "w"), indent=1)
def sync(rt):
    from furiosa.torch import current_stream
    s = getattr(current_stream(torch.device(rt.device)), "synchronize", None)
    if callable(s): s()
ids = torch.randint(1000, 50000, (192,), generator=torch.Generator().manual_seed(0)).tolist()
with cache_context(root_dir="/work/julia2/chunk/.compile_cache"):
    t = time.perf_counter(); rt = R.ChunkRuntime(J.build_model(torch.bfloat16), "furiosa:0"); res["init_s"] = time.perf_counter() - t; save()
    for i in range(2):
        t = time.perf_counter(); rt.chunk(ids[i * 64:(i + 1) * 64]); sync(rt); res[f"chunk{i}_s"] = time.perf_counter() - t; save(); print(res, flush=True)
    # 페이지 2 경로(이전 페이지 어텐션+merge) 합성 워밍업: 현재 페이지를 이전 페이지로 취급
    saved = rt.states, rt.position, rt.consumed
    rt.states = [list(s) if isinstance(s, list) else s for s in rt.states]
    for s in rt.states:
        if isinstance(s, list) and s: s.append(s[-1])
    rt.position = R.PAGE
    t = time.perf_counter(); rt.chunk(ids[128:192]); sync(rt); res["page2_chunk_s"] = time.perf_counter() - t; save()
    rt.states, rt.position, rt.consumed = saved
print(json.dumps(res, indent=1))
