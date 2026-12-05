"""마이크로 청크 코어(64)를 Julia-2 NPU 친화 분해(Prep/TriInv/Recur, 상태 입출력)로 컴파일. 작업 캐시만 사용."""
import sys, time, json, os, torch
sys.path.insert(0, "/work/fha"); sys.path.insert(0, "/work/julia2")
os.environ["FURIOSA_REQUIRE_NPU"] = "1"
from furiosa.torch.config import cache_context
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
from compiler_engine.renegade_diffusion_compiler import _configure_fused_pes, _NPUBlock
import julia2_npu as J
_configure_fused_pes()

class RecurS(torch.nn.Module):   # J.Recur와 같은 식, 초기 상태 입력 + 최종 상태 출력 (n=1 청크)
    def forward(self, q, k, kb, vb, cum, inv, intra, S):
        new_v = inv @ vb
        k_cum = inv @ (kb * cum.exp().unsqueeze(-1))
        qe = q * cum.exp().unsqueeze(-1)
        ke = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
        cd = cum[..., -1].exp()[..., None, None]
        vn = new_v[:, :, 0] - k_cum[:, :, 0] @ S
        out = qe[:, :, 0] @ S + intra[:, :, 0] @ vn
        S2 = S * cd[:, :, 0] + ke[:, :, 0].transpose(-1, -2) @ vn
        return out, S2

stage = sys.argv[1]  # prep | tri | rec | all
C, H, D = 64, 16, 128
gen = torch.Generator().manual_seed(0)
q, k, v = (torch.randn(1, C, H, D, generator=gen) for _ in range(3))
g = -torch.rand(1, C, H, generator=gen) * 0.5
beta = torch.rand(1, C, H, generator=gen)
S0 = torch.randn(1, H, D, D, generator=gen) * 0.1
with torch.inference_mode():
    ro, rs = torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=S0, output_final_state=True, use_qk_l2norm_in_kernel=True)
    prep, tri, rec = J.Prep(D), J.TriInv(), RecurS()
    cq, ck, ckb, cvb, ccum, cut, cint = prep(q, k, v, g, beta)
    cinv = tri(cut)
    eo, es = rec(cq, ck, ckb, cvb, ccum, cinv, cint, S0)
    eo = eo.reshape(1, H, C, D).transpose(1, 2)
cs = lambda a, b: float(torch.nn.functional.cosine_similarity(a.flatten().float(), b.flatten().float(), 0))
res = {"cpu_decomp_vs_hf": {"out_cos": cs(eo, ro), "state_cos": cs(es, rs), "out_maxabs": float((eo - ro).abs().max()), "state_maxabs": float((es - rs).abs().max())}}
def run(name, mod, args, ref):
    blk = _NPUBlock(mod.to("furiosa:0"), "julia2chunk", name)
    dev = [a.to("furiosa:0") for a in args]
    t = time.perf_counter(); out = blk(*dev)
    out = [o.cpu().float() for o in (out if isinstance(out, (tuple, list)) else (out,))]
    r = {"first_call_s": time.perf_counter() - t}
    ref = ref if isinstance(ref, (tuple, list)) else (ref,)
    r["cos"] = [cs(a, b) for a, b in zip(out, ref)]; r["maxabs"] = [float((a - b.float()).abs().max()) for a, b in zip(out, ref)]
    res[name] = r; json.dump(res, open("/work/julia2/chunk/core_test2_%s.json" % stage, "w"), indent=1); print(name, r, flush=True)
with cache_context(root_dir="/work/julia2/chunk/.compile_cache"), torch.inference_mode():
    if stage in ("prep", "all"): run("prep64", prep, [q, k, v, g, beta], (cq, ck, ckb, cvb, ccum, cut, cint))
    if stage in ("tri", "all"): run("tri64", tri, [cut], cinv)
    if stage in ("rec", "all"): run("rec64", rec, [cq, ck, ckb, cvb, ccum, cinv, cint, S0], (eo.transpose(1, 2).reshape(1, H, C, D), es))
print(json.dumps(res, indent=1))
