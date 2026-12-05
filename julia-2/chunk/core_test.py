"""마이크로 청크 코어(64 삼각 루프) 단독 컴파일+실행 가능성 확인. 작업 캐시만 사용."""
import sys, time, json, torch
sys.path.insert(0, "/work/fha")
from furiosa.torch.config import cache_context
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
import os; os.environ["FURIOSA_REQUIRE_NPU"] = "1"
from compiler_engine.renegade_diffusion_compiler import _configure_fused_pes, _NPUBlock
_configure_fused_pes()
class Core(torch.nn.Module):
    def forward(self, q, k, v, g, beta, state):
        o, s = torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True)
        return o, s
gen = torch.Generator().manual_seed(0)
C, H, D = 64, 16, 128
q, k, v = (torch.randn(1, C, H, D, generator=gen).bfloat16() for _ in range(3))
g = -torch.rand(1, C, H, generator=gen) * 0.5
beta = torch.rand(1, C, H, generator=gen).bfloat16()
st = (torch.randn(1, H, D, D, generator=gen) * 0.1)
with torch.inference_mode():
    ro, rs = Core()(q.float(), k.float(), v.float(), g, beta.float(), st)
res = {}
with cache_context(root_dir="/work/julia2/chunk/.compile_cache"), torch.inference_mode():
    blk = _NPUBlock(Core(), "julia2chunk", "core64")
    args = [x.to("furiosa:0") for x in (q, k, v, g, beta, st)]
    t = time.perf_counter(); o, s = blk(*args); o, s = o.cpu().float(), s.cpu().float(); res["first_call_s"] = time.perf_counter() - t
    ts = []
    for _ in range(5):
        t = time.perf_counter(); o2, s2 = blk(*args); o2.cpu(); ts.append(time.perf_counter() - t)
    res["steady_ms"] = sorted(ts)[2] * 1e3
cs = lambda a, b: float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), 0))
res.update(out_cos=cs(o, ro), out_maxabs=float((o - ro).abs().max()), state_cos=cs(s, rs), state_maxabs=float((s - rs).abs().max()))
print(json.dumps(res, indent=1)); json.dump(res, open("/work/julia2/chunk/core_test.json", "w"), indent=1)
