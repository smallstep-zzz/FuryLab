import sys, time, json, torch
sys.path.insert(0, "/work/julia2/chunk"); sys.path.insert(0, "/work/julia2/fhaport")
torch.set_num_threads(16)
import julia2_fha as J, microchunk as M
model = J.build_model(torch.float32)
for N in [int(x) for x in sys.argv[1].split(",")]:
    ids = torch.randint(1000, 50000, (N,), generator=torch.Generator().manual_seed(0)).tolist()
    t = time.time()
    with torch.inference_mode():
        st = M.new_states(model); x, p = M.run(model, ids, st, 0, 64); l = M.logits(model, x)
    top = l.topk(2); torch.save(l, f"/work/julia2/chunk/ref_{N}.pt")
    print(N, round(time.time() - t, 1), "s", int(top.indices[0]), int(top.indices[1]), float(top.values[0] - top.values[1]), flush=True)
