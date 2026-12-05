"""긴 텍스트판 capture: 순차+청크 런타임의 컴파일 요청을 한 프로세스에서 모두 기록(fxbex replay 형식)."""
import sys, json, time
ROOT = "/work/julia2/pkglong/build/source"
sys.path.insert(0, ROOT + "/python")
from furiosa.torch.config import cache_context
from tplmachine.fxb_export.capture import capture
res = {}
def save(): json.dump(res, open("/work/julia2/pkglong/capture.json", "w"), indent=1)
with cache_context(root_dir="/work/julia2/pkglong/.compile_cache_capture"), capture(ROOT) as stats:
    from julia2_rngd_long.engine import Engine
    t = time.perf_counter(); eng = Engine(ROOT + "/weights"); res["init_s"] = time.perf_counter() - t; save()
    t = time.perf_counter(); eng.warmup(); res["warmup_s"] = time.perf_counter() - t
    res["compile_calls"] = stats.compile_calls; save()
print(json.dumps(res, indent=1))
