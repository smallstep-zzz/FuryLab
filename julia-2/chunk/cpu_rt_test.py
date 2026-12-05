import sys, json, torch
sys.path.insert(0, "/work/julia2/chunk"); sys.path.insert(0, "/work/julia2/fhaport")
torch.set_num_threads(16)
import julia2_fha as J, chunk_runtime as R
model = J.build_model(torch.float32)
g = torch.Generator().manual_seed(2); res = {}
cs = lambda a, b: float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), 0))
for n in [64, 128, 640]:
    ids = torch.randint(1000, 50000, (n,), generator=g).tolist()
    with torch.inference_mode():
        hf = model(torch.tensor([ids])).logits[0, -1]
        rt = R.ChunkRuntime(model, "cpu")
        for i in range(0, n, 64): x = rt.chunk(ids[i:i + 64])
        l = model.lm_head(model.model.norm(x[:, -1:]))[0, 0]
    res[n] = {"cos": cs(l, hf), "maxabs": float((l - hf).abs().max()), "top1": int(l.argmax()) == int(hf.argmax())}
    print(n, res[n], flush=True)
json.dump(res, open("/work/julia2/chunk/cpu_rt_test.json", "w"))
