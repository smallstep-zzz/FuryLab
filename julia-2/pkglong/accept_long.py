"""긴 텍스트판 수락 검사(소비자 환경 consumer-long, 제작 경로 없음): 로드 시간, 짧은/긴 예제 수치, 초과 거절, 거절 뒤 정상 요청."""
import sys, json, time, torch
from fxbex.runtime import Session
pkg, out = sys.argv[1], sys.argv[2]
rep = {}
def save(): json.dump(rep, open(out, "w"), indent=1)
ref = torch.load("/work/julia2/ref_fp32.pt")
lref = json.load(open("/work/julia2/pkglong/long_ref.json"))
EXA = {"state": {"ticket": "I was charged twice for my subscription and want a refund."},
       "questions": {"team": {"type": "choice", "instructions": "Which team should handle this ticket?",
                              "criteria": {"billing": "Payments: charges, refunds, invoices", "tech": "Technical support: login, app errors"}}}}
NOUL = {"state": "Customer reports the app crashes on login after the update.",
        "questions": {"urgent": {"type": "noul", "instructions": "Is this urgent?"}}}
Q = {"team": EXA["questions"]["team"], "urgent": {"type": "noul", "instructions": "Is this urgent?"}}
def long_state(words):
    return "Customer ticket log: " + " ".join("entry%d was reviewed and closed without change." % i for i in range(words))
def call(s, x):
    try: return s.predict(x)
    except Exception as e: return dict(valid=False, error=type(e).__name__ + ": " + str(e)[:300])
def probs(r, name): return list(r["results"][name]["probabilities"].values())
t0 = time.perf_counter()
with Session(pkg, report_dir="/work/julia2/pkglong/accept-report") as s:
    rep["load_s"] = time.perf_counter() - t0; save()
    ad = getattr(s, "adapter", None)
    rep["adapter_load_seconds"] = getattr(ad, "load_seconds", None)
    for tag, payload, name, c in (("short_choice", EXA, "team", "a"), ("short_noul", NOUL, "urgent", "b")):
        t = time.perf_counter(); r = call(s, payload); dt = time.perf_counter() - t
        n = ref[c]["nopt"]; refp = ref[c]["logits"][0, :n].softmax(0).tolist()
        if r.get("valid"):
            p = probs(r, name)
            rep[tag] = dict(seconds=dt, max_abs_prob_diff=max(abs(a - b) for a, b in zip(p, refp)), answer=r["results"][name]["answer"],
                            prompt_tokens=r["results"][name]["prompt_tokens"])
        else: rep[tag] = dict(valid=False, error=r.get("error"))
        save()
    t = time.perf_counter(); r2 = call(s, EXA); rep["short_repeat_seconds"] = time.perf_counter() - t
    rep["short_repeat_equal"] = r2.get("results") == call(s, EXA).get("results"); save()
    words = lref["words"]
    t = time.perf_counter(); rl = call(s, {"state": long_state(words), "questions": Q}); dt = time.perf_counter() - t
    if rl.get("valid"):
        rep["long"] = dict(seconds=dt, prompt_tokens={n: rl["results"][n]["prompt_tokens"] for n in Q},
                           ref_tokens=lref["tokens"], answers={n: rl["results"][n]["answer"] for n in Q},
                           max_abs_prob_diff={n: max(abs(a - b) for a, b in zip(probs(rl, n), lref[n]["probs"])) for n in Q},
                           ref_probs={n: lref[n]["probs"] for n in Q}, npu_probs={n: probs(rl, n) for n in Q})
    else: rep["long"] = dict(valid=False, error=rl.get("error"))
    save()
    t = time.perf_counter(); rl2 = call(s, {"state": long_state(words), "questions": Q}); rep["long_repeat_seconds"] = time.perf_counter() - t
    rep["long_repeat_equal"] = rl2.get("results") == rl.get("results"); save()
    over = call(s, {"state": long_state(int(words * 4.2)), "questions": {"team": Q["team"]}})
    rep["over_limit"] = dict(valid=over.get("valid"), error=over.get("error"));
    after = call(s, EXA); rep["valid_after_rejection"] = bool(after.get("valid")) and after.get("results") == r2.get("results")
    bad = [call(s, x) for x in ({}, {"state": "x"}, {"state": "x", "questions": {"q": {"type": "bogus"}}}, {"state": "", "questions": EXA["questions"]})]
    rep["rejected_bad_inputs"] = [(b.get("valid"), b.get("error")) for b in bad]
    ev = getattr(ad, "last_evidence", None)
    rep["last_evidence"] = ev; save()
rep["total_s"] = time.perf_counter() - t0; save()
print(json.dumps(rep)[:2500])
