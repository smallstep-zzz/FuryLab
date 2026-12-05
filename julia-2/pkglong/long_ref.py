"""긴 입력 예제의 CPU fp32 기준 확률(청크 CPU 오라클). 패키지 파이썬 소스·토크나이저를 그대로 사용."""
import sys, json, torch
PKG = "/work/julia2/pkglong/out/source"
sys.path.insert(0, PKG + "/python"); sys.path.insert(0, "/work/julia2/chunk")
torch.set_num_threads(16)
from julia2_rngd_long import prompt as P
from julia2_rngd_long.model import build_model
import microchunk as M
from tokenizers import Tokenizer
tok = Tokenizer.from_file(PKG + "/tokenizer/tokenizer.json")
def long_state(words):
    return "Customer ticket log: " + " ".join("entry%d was reviewed and closed without change." % i for i in range(words))
Q = {"team": {"type": "choice", "instructions": "Which team should handle this ticket?", "criteria": {"billing": "Payments: charges, refunds, invoices", "tech": "Technical support: login, app errors"}},
     "urgent": {"type": "noul", "instructions": "Is this urgent?"}}
def build(words):
    st = long_state(words)
    return st, {n: tok.encode(P.render(st, q["type"], q.get("instructions", ""), P.options_for(q)), add_special_tokens=False).ids for n, q in Q.items()}
lo, hi = 1, 4000
while lo < hi:
    mid = (lo + hi) // 2
    if len(build(mid)[1]["team"]) < 8200: lo = mid + 1
    else: hi = mid
words = lo; st, ids = build(words)
model = build_model(PKG + "/weights", torch.float32)
out = {"words": words, "tokens": {n: len(v) for n, v in ids.items()}}
with torch.inference_mode():
    for n, q in Q.items():
        stt = M.new_states(model); x, p = M.run(model, ids[n], stt, 0, 64); l = M.logits(model, x)
        k = len(P.options_for(q)); out[n] = {"probs": l[:k].softmax(0).tolist(), "top2_gap": float(l[:k].topk(2).values.diff().abs())}
        print(n, out[n], flush=True)
json.dump(out, open("/work/julia2/pkglong/long_ref.json", "w"), indent=1)
