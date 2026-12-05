"""소비자 환경(제작 경로 없음)에서 패키지 Session 수락 검사: 수치·경계·거부 후 정상 요청·지연."""
import sys, json, time, statistics
import torch, furiosa.torch as sdk
from fxbex.runtime import Session
pkg, out = sys.argv[1], sys.argv[2]
sdk.config.set_cpu_fallback(False); sdk.set_fusion(8); sdk.set_mesh_kind(sdk.MeshKind.Single())
ref = torch.load("/work/julia2/ref_fp32.pt"); rep = {}
EXA = {"state": {"ticket": "I was charged twice for my subscription and want a refund."},
       "questions": {"team": {"type": "choice", "instructions": "Which team should handle this ticket?",
                              "criteria": {"billing": "Payments: charges, refunds, invoices", "tech": "Technical support: login, app errors"}}}}
NOUL = {"state": "Customer reports the app crashes on login after the update.",
        "questions": {"urgent": {"type": "noul", "instructions": "Is this urgent?"}}}
def call(s, x):
    try: return s.predict(x)
    except Exception as e: return dict(valid=False, error=type(e).__name__ + ": " + str(e)[:200])
def probs(r, name): return list(r["results"][name]["probabilities"].values())
with Session(pkg, report_dir="/work/julia2/accept-report") as s:
    sys.path.insert(0, str(s.root / "python"))
    from julia2_rngd import prompt as P
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(s.root / "tokenizer/tokenizer.json"))
    r1 = s.predict(EXA); r2 = s.predict(EXA); rn = s.predict(NOUL)
    sdk.current_stream(torch.device("furiosa:0")).synchronize()
    rep["valid"] = [r1["valid"], r2["valid"], rn["valid"]]
    rep["deterministic_repeat"] = r1["results"] == r2["results"]
    for tag, r, name, c in (("choice", r1, "team", "a"), ("noul", rn, "urgent", "b")):
        n = ref[c]["nopt"]; refp = ref[c]["logits"][0, :n].softmax(0).tolist(); p = probs(r, name)
        rep[tag] = dict(npu=p, fp32_ref=refp, max_abs_prob_diff=max(abs(a - b) for a, b in zip(p, refp)),
                        answer=r["results"][name]["answer"], ref_answer=["billing", "tech"][refp.index(max(refp))] if tag == "choice" else ["true", "false"][refp.index(max(refp))],
                        prompt_tokens=r["results"][name]["prompt_tokens"])
    # 경계: 정확히 128 토큰 허용, 129 거부(자르지 않음), 거부 뒤 정상 요청
    def tokens(word_count):
        st = " ".join(["word"] * word_count)
        q = EXA["questions"]["team"]
        return st, len(tok.encode(P.render(st, q["type"], q["instructions"], P.options_for(q)), add_special_tokens=False).ids)
    lo = 1
    while tokens(lo)[1] < 128: lo += 1
    at = tokens(lo)
    rep["boundary_words"] = lo; rep["boundary_tokens"] = at[1]
    ok = call(s, {"state": at[0], "questions": EXA["questions"]})
    over = call(s, {"state": tokens(lo + 1)[0], "questions": EXA["questions"]})
    rep["at_limit"] = dict(tokens=at[1], valid=ok["valid"], error=ok.get("error"))
    rep["over_limit"] = dict(tokens=tokens(lo + 1)[1], valid=over["valid"], error=over.get("error"))
    bad = [call(s, x) for x in ({}, {"state": "x"}, {"state": "x", "questions": {"q": {"type": "bogus"}}},
                                  {"state": "", "questions": EXA["questions"]},
                                  {"state": "x", "questions": {str(i): EXA["questions"]["team"] for i in range(9)}})]
    rep["rejected_bad_inputs"] = [(b["valid"], b.get("error")) for b in bad]
    after = s.predict(EXA); rep["valid_after_rejections"] = after["valid"] and after["results"] == r1["results"]
    for _ in range(3): s.predict(EXA)
    t = []
    for _ in range(30):
        a = time.perf_counter(); s.predict(EXA); sdk.current_stream(torch.device("furiosa:0")).synchronize(); t.append(time.perf_counter() - a)
    rep["latency_one_question_unprofiled_s"] = dict(median=statistics.median(t), min=min(t), max=max(t), n=len(t), scope="Session.predict incl. tokenization and softmax; one question; after 3 warmups")
rep["cpu_fallback_enabled"] = sdk.config.get_cpu_fallback()
json.dump(rep, open(out, "w"), indent=1)
print(json.dumps(rep)[:1500])
