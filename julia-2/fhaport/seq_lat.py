"""Julia-2 FHA 순차 런타임: warm(컴파일 워밍업) | measure(지연+logits). 작업별 캐시는 cache_context로만 지정."""
import sys, time, json, statistics, torch
sys.path.insert(0, "/work/julia2/fhaport")
mode, out = sys.argv[1], sys.argv[2]
import julia2_fha as J
from furiosa.torch.config import cache_context
CACHE = "/work/julia2/fhaport/.compile_cache"
NP = 64
g = torch.Generator().manual_seed(0)
ids = torch.randint(1000, 50000, (NP,), generator=g).tolist()
res = {"mode": mode}
def sync(rt):
    from furiosa.torch import current_stream
    s = getattr(current_stream(torch.device(rt.device)), "synchronize", None)
    if callable(s): s()
def save(): json.dump(res, open(out, "w"), indent=1)
ref = None
if mode == "measure":
    with torch.inference_mode():
        m = J.build_model(torch.float32)
        ref = m(torch.tensor([ids])).logits[0, -1].float()
        del m
    res["ref_top"] = int(ref.argmax())
with cache_context(root_dir=CACHE):
    t0 = time.perf_counter()
    rt = J.Julia2Sequential(capacity=1024, page_size=512).rt
    res["init_s"] = time.perf_counter() - t0; save()
    if mode == "warm":
        for i, t in enumerate(ids[:3]):
            t1 = time.perf_counter(); rt.step(t, compiling=True, return_logits=(i == 2)); sync(rt)
            res[f"warm_step{i}_s"] = time.perf_counter() - t1; save()
        t1 = time.perf_counter(); rt.warm_page_routes(ids[0]); sync(rt)
        res["warm_page_routes_s"] = time.perf_counter() - t1; save()
    else:
        rt.reset(); lat = []; out_logits = None
        for i, t in enumerate(ids):
            t1 = time.perf_counter(); r = rt.step(t, return_logits=(i == NP - 1)); sync(rt)
            lat.append(time.perf_counter() - t1)
            if r is not None: out_logits = r
        res["prefill64_total_s"] = sum(lat); res["first_step_s"] = lat[0]
        res["page1_step_median_ms"] = statistics.median(lat[1:]) * 1e3
        res["page1_step_p90_ms"] = sorted(lat[1:])[int(.9 * (NP - 2))] * 1e3
        a, b = out_logits.float(), ref
        res["logits_cos"] = float(torch.nn.functional.cosine_similarity(a, b, 0))
        res["logits_max_abs"] = float((a - b).abs().max()); res["top_match"] = int(a.argmax()) == int(b.argmax())
        save()
        # page 2: 합성 위치(warm_page_routes 방식)
        saved = rt.states, rt.position, rt.consumed_ids
        rt.states = [list(s) if sp[0] == "full" else s for s, sp in zip(rt.states, rt.state_specs)]
        rt.position, rt.consumed_ids = rt.page_size, []
        lat2 = []
        try:
            for i in range(16):
                t1 = time.perf_counter(); rt.step(ids[i], return_logits=False); sync(rt); lat2.append(time.perf_counter() - t1)
        finally:
            rt.states, rt.position, rt.consumed_ids = saved
        res["page2_step_median_ms"] = statistics.median(lat2[1:]) * 1e3; res["page2_first_ms"] = lat2[0] * 1e3
        # prefix 분기
        rt.reset()
        for t in ids[:48]: rt.step(t, return_logits=False)
        rt.save_prefix(); sync(rt)
        t1 = time.perf_counter(); n = rt.restore_prefix(ids); res["restore_ms"] = (time.perf_counter() - t1) * 1e3; res["restore_pos"] = n
        save()
print(json.dumps(res, indent=1))
