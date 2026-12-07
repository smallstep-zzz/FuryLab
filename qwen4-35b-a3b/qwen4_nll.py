"""Teacher-forced next-token NLL / top-1 accuracy on several short texts (positions < LMAX). usage: qwen4_nll.py PACK [REF.pt from qwen4_ref.py]"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import qwen4_engine as E, qwen4_port as P
from tokenizers import Tokenizer
TEXTS = [
 "The mitochondrion is a double-membrane-bound organelle found in most eukaryotic organisms. Mitochondria generate most of the cell's supply of adenosine triphosphate, which is used as a source of chemical energy. They were first discovered by Albert von Kolliker in 1857.",
 "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1",
 "조선은 1392년 이성계가 세운 나라로, 1910년까지 약 500년 동안 한반도를 다스렸다. 세종대왕은 1443년 훈민정음을 창제하였고, 이는 오늘날 한글의 바탕이 되었다.",
 "The quick brown fox jumps over the lazy dog. A journey of a thousand miles begins with a single step. To be, or not to be, that is the question: whether it is nobler in the mind to suffer the slings and arrows of outrageous fortune.",
 "In 1905, Albert Einstein published four groundbreaking papers. They covered the photoelectric effect, Brownian motion, special relativity, and the equivalence of mass and energy, expressed by the famous equation E = mc^2.",
 "Q: What is 17 plus 25?\nA: 17 plus 25 equals 42.\nQ: What is 9 times 8?\nA: 9 times 8 equals 72.\nQ: What is 100 minus 37?\nA: 100 minus 37 equals 63.",
]
tok = Tokenizer.from_str(P._get("tokenizer-compat/tokenizer.json", "bytes=0-").decode())
eng = E.Engine(sys.argv[1])
tot, n, hit = 0.0, 0, 0
ref = torch.load(sys.argv[2]) if len(sys.argv) > 2 else None
agree, kl = 0, 0.0
for i, t in enumerate(TEXTS):
    ids = tok.encode(t).ids[:P.LMAX - 1]; eng.reset()
    for pos in range(len(ids) - 1):
        lp = eng.step(ids[:pos + 1], pos).log_softmax(-1)
        tot += -lp[ids[pos + 1]].item(); n += 1; hit += int(lp.argmax()) == ids[pos + 1]
        if ref:
            assert ref[i]["ids"].tolist() == ids, "reference was made with other tokens"
            r = ref[i]["logp"][pos]
            agree += int(lp.argmax()) == int(r.argmax()); kl += (r.exp() * (r - lp.float().cpu()[:r.numel()])).sum().item()
print(f"{os.path.basename(sys.argv[1])}: positions {n}  NLL {tot / n:.4f}  perplexity {math.exp(tot / n):.2f}  next-token top-1 accuracy {hit / n * 100:.1f}%")
if ref:
    print(f"vs original: top-1 agreement {agree / n * 100:.1f}%  mean KL(original||pack) {kl / n:.4f}")
