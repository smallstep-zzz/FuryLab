"""Long-context probe through Slots: a code word at the start, N filler tokens, then the question. Prints prefill time, decode ms/token and the answer.
usage: qwen4_needle.py PACK N_FILLER_TOKENS [new=12]"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen4_engine as E, qwen4_port as P, qwen4_daemon as D
from tokenizers import Tokenizer
tok = Tokenizer.from_file(os.environ.get("FF_TOKENIZER", "/root/.cache/furyfast/q4hf_128k/tokenizer.json"))
N = int(sys.argv[2]); NEW = int(sys.argv[3]) if len(sys.argv) > 3 else 12
eng = E.Engine(sys.argv[1]); S = D.Slots(eng, 2)
filler = "The river bends twice before it reaches the old stone bridge, where the market opens at dawn. "
head = tok.encode("Note: the secret code is 7391. Remember it.\n").ids
tail = tok.encode("\nQuestion: What is the secret code?\nAnswer: The secret code is").ids
mid = tok.encode(filler * (N // 19 + 2)).ids[:N]
ids = head + mid + tail
t0 = time.time(); lg = S.prefill("a", ids); pre = time.time() - t0
out = [int(lg.argmax())]; t1 = time.time()
for _ in range(NEW - 1):
    out.append(int(S.decode("a", out[-1]).argmax()))
dec = (time.time() - t1) / (NEW - 1)
print(json.dumps(dict(prompt_tokens=len(ids), prefill_s=round(pre, 1), prefill_ms_per_tok=round(pre / len(ids) * 1000, 1), decode_ms_per_tok=round(dec * 1000, 1), answer=tok.decode(out), lmax=P.LMAX)), flush=True)
