import sys, time, json, statistics, torch
sys.path.insert(0, "/work/julia2/chunk"); sys.path.insert(0, "/work/julia2/fhaport"); sys.path.insert(0, "/work/fha")
N, out = int(sys.argv[1]), sys.argv[2]
from furiosa.torch.config import cache_context
import julia2_fha as J, chunk_runtime as R
res = {"N": N}
def save(): json.dump(res, open(out, "w"), indent=1)
ids = torch.randint(1000, 50000, (N,), generator=torch.Generator().manual_seed(0)).tolist()
cs = lambda a, b: float(torch.nn.functional.cosine_similarity(a.flatten().float(), b.flatten().float(), 0))
with torch.inference_mode():
    m32 = J.build_model(torch.float32); ref = m32(torch.tensor([ids])).logits[0, -1]; del m32
top2 = ref.topk(2); res["ref_top"] = int(top2.indices[0]); res["ref_top2"] = int(top2.indices[1]); res["ref_margin"] = float(top2.values[0]-top2.values[1]); save()
def sync(rt):
    from furiosa.torch import current_stream
    s = getattr(current_stream(torch.device(rt.device)), "synchronize", None)
    if callable(s): s()
with cache_context(root_dir="/work/julia2/chunk/.compile_cache"):
    from compiler_engine.qwen35_paged_runtime import QwenPagedRuntime
    cap = ((N + 63) // 64 + 40) * 64
    seq = QwenPagedRuntime(J.build_model(torch.bfloat16), capacity=max(cap, 1024), page_size=512)
    rt = R.ChunkRuntime(J.build_model(torch.bfloat16), "furiosa:0", seq_rt=seq)
    import os
    lseq = None
    if not os.environ.get("SKIP_SEQ"):
        t = time.perf_counter(); seq.reset(); lseq = None
        for j, tkn in enumerate(ids): lseq = seq.step(int(tkn), return_logits=(j == len(ids)-1))
        res["seq_all_s"] = time.perf_counter() - t; res["seq_cos_vs_hf"] = cs(lseq, ref); res["seq_top1"] = int(lseq.argmax()) == int(ref.argmax()); save()
    rt.reset()
    lat = []; t0 = time.perf_counter(); i = 0
    body = ids[:-1]
    while i + 64 <= len(body):
        t = time.perf_counter(); rt.chunk(body[i:i + 64]); sync(rt); lat.append(time.perf_counter() - t); i += 64
        res["chunks_done"] = len(lat); res["chunk_s_list_head"] = [round(x, 3) for x in lat[:4]]
        if len(lat) > 2: res["chunk_median_s"] = statistics.median(lat[2:])
        res["elapsed_s"] = time.perf_counter() - t0; save()
    seq.position, seq.consumed_ids, seq.states = rt.position, rt.consumed, rt.states
    for tkn in ids[i:-1]: seq.step(int(tkn), return_logits=False)
    t = time.perf_counter(); l = seq.step(int(ids[-1]), return_logits=True); res["last_seq_step_s"] = time.perf_counter() - t
    res["total_prefill_s"] = time.perf_counter() - t0
    res["cos_vs_hf_fp32"] = cs(l, ref); res["maxabs"] = float((l - ref).abs().max()); res["top1"] = int(l.argmax()) == int(ref.argmax()); res["tail_tokens_seq"] = len(ids) - i
    if lseq is not None: res["chunk_vs_seq_cos"] = cs(l, lseq); res["chunk_top1_vs_seq"] = int(l.argmax()) == int(lseq.argmax())
    top2l = l.topk(2); res["chunk_top2_gap"] = float(top2l.values[0]-top2l.values[1]); res["chunk_top2_equal"] = bool(top2l.values[0] == top2l.values[1]); res["chunk_rank_of_ref_top"] = int((l > l[int(ref.argmax())]).sum()); save()
    import os
    extra = float(os.environ.get("EXTRA_S", "0")); lat2 = []; te = time.perf_counter()
    while time.perf_counter() - te < extra and rt.position + 64 <= cap:
        t = time.perf_counter(); rt.chunk(ids[:64]); sync(rt); lat2.append(time.perf_counter() - t)
    if lat2: res["extra_chunks"] = len(lat2); res["steady_chunk_median_s"] = statistics.median(lat2); res["steady_chunk_min_s"] = min(lat2); save()
print(json.dumps(res, indent=1))
