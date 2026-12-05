import sys, time, json, statistics, torch
sys.path.insert(0, "/work/julia2/chunk"); sys.path.insert(0, "/work/julia2/fhaport"); sys.path.insert(0, "/work/fha")
N, out = int(sys.argv[1]), sys.argv[2]
from furiosa.torch.config import cache_context
import julia2_fha as J, chunk_runtime as R
res = {"N": N}
def save(): json.dump(res, open(out, "w"), indent=1)
ids = torch.randint(1000, 50000, (N,), generator=torch.Generator().manual_seed(0)).tolist()
cs = lambda a, b: float(torch.nn.functional.cosine_similarity(a.flatten().float(), b.flatten().float(), 0))
ref = torch.load(f"/work/julia2/chunk/ref_{N}.pt")
t2 = ref.topk(2); res.update(ref_top=int(t2.indices[0]), ref_top2=int(t2.indices[1]), ref_margin=float(t2.values[0] - t2.values[1])); save()
def sync(rt):
    from furiosa.torch import current_stream
    s = getattr(current_stream(torch.device(rt.device)), "synchronize", None)
    if callable(s): s()
with cache_context(root_dir="/work/julia2/chunk/.compile_cache"):
    from compiler_engine.qwen35_paged_runtime import QwenPagedRuntime
    cap = (N // 64 + 3) * 64
    seq = QwenPagedRuntime(J.build_model(torch.bfloat16), capacity=cap, page_size=512)
    rt = R.ChunkRuntime(J.build_model(torch.bfloat16), "furiosa:0", seq_rt=seq)
    lat, pg = [], []; t0 = time.perf_counter(); body = ids[:-1]; i = 0
    while i + 64 <= len(body):
        pg.append(rt.position // 512 + 1)
        t = time.perf_counter(); rt.chunk(body[i:i + 64]); sync(rt); lat.append(time.perf_counter() - t); i += 64
        if len(lat) % 16 == 0:
            res["chunks_done"] = len(lat); res["elapsed_s"] = time.perf_counter() - t0; save()
    res["chunks_done"] = len(lat); res["chunk_loop_s"] = time.perf_counter() - t0
    by = {}
    for p, l in zip(pg[2:], lat[2:]): by.setdefault(p, []).append(l)
    res["per_page_count_median_ms"] = {str(p): round(statistics.median(v) * 1e3, 1) for p, v in by.items() if p in (1, 2, 4, 8, 16, 32, 48, 64, 65) or p == max(by)}
    res["chunk_median_ms_all"] = round(statistics.median(lat[2:]) * 1e3, 1); res["first_two_chunks_s"] = [round(x, 2) for x in lat[:2]]
    save()
    seq.position, seq.consumed_ids, seq.states = rt.position, rt.consumed, rt.states
    for tkn in ids[i:-1]: seq.step(int(tkn), return_logits=False)
    t = time.perf_counter(); l = seq.step(int(ids[-1]), return_logits=True); res["last_seq_step_s"] = time.perf_counter() - t
    res["total_s"] = time.perf_counter() - t0; res["tail_tokens_seq"] = len(ids) - i
    res["cos_vs_cpu_chunk_oracle"] = cs(l, ref); res["maxabs"] = float((l - ref).abs().max()); res["top1"] = int(l.argmax()) == int(ref.argmax())
    tl = l.topk(2); res["chunk_top2_gap"] = float(tl.values[0] - tl.values[1]); res["chunk_top2_equal"] = bool(tl.values[0] == tl.values[1]); save()
print(json.dumps(res, indent=1))
