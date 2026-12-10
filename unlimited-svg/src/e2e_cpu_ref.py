"""CPU reference: the original HF model (vision + LM) greedy from model.infer's inputs, N new tokens.
usage: e2e_cpu_ref.py IMAGE N OUT.pt"""
import sys
import time

import torch
from common import load
from e2e_common import prepare

torch.Tensor.cuda = lambda self, *a, **k: self   # the remote code moves masks to CUDA; stay on CPU
image, N, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
tok, model = load()
ids, mask, x = prepare(tok, image)
t = time.time()
with torch.no_grad():
    y = model.generate(ids[None], images=[(torch.zeros(1, 3, 1024, 1024, dtype=torch.bfloat16), x)],
                       images_seq_mask=mask[None], images_spatial_crop=torch.tensor([[1, 1]]),
                       do_sample=False, num_beams=1, max_new_tokens=N, no_repeat_ngram_size=0, repetition_penalty=1.0,
                       eos_token_id=tok.eos_token_id, use_cache=True)
new = y[0, ids.shape[0]:].tolist()
print(f"{len(new)} tokens in {time.time() - t:.0f}s", flush=True)
torch.save(dict(ids=ids, tokens=new), out)
print(repr(tok.decode(new)[:600]))
