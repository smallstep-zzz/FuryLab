"""CPU: static LM (Prefill + Decode) vs the HF model on the same embeddings, greedy for N tokens.
usage: check_lm_static.py LMAX T N"""
import sys
import torch
from common import load
from lm_static import Weights, Prefill, Decode, Host

LMAX, T, N = (int(a) for a in sys.argv[1:4])
torch.manual_seed(0)
tok, model = load()
lm = model.model
Base = sys.modules[type(lm.layers[1].mlp).__module__].DeepseekV2Model
img = torch.load("vision_ref_1024.pt")["output"][0]                       # [256, 1280] vision tokens
ids = tok(" SVG:", add_special_tokens=False, return_tensors="pt").input_ids[0]
emb = torch.cat((img, lm.embed_tokens(ids))).to(torch.bfloat16)
n = emb.shape[0]

w = Weights(model).eval()
pre, dec, host = Prefill(w).eval(), Decode(w).eval(), Host(model, LMAX)
with torch.no_grad():
    # HF reference: prefill then greedy decode with its own cache
    out = Base.forward(lm, inputs_embeds=emb[None], use_cache=True, return_dict=True)
    past, ref_logits, ref_tok = out.past_key_values, [], []
    h = out.last_hidden_state[:, -1]
    for i in range(N):
        lg = model.lm_head(h).float()[0]
        ref_logits.append(lg); ref_tok.append(int(lg.argmax()))
        out = Base.forward(lm, inputs_embeds=lm.embed_tokens(torch.tensor([[ref_tok[-1]]])), past_key_values=past,
                           position_ids=torch.tensor([[n + i]]), use_cache=True, return_dict=True)
        past, h = out.past_key_values, out.last_hidden_state[:, -1]
    # static form
    r = pre(*host.prefill_inputs(emb, T))
    lg, kv = r[0].float()[0], host.caches(list(r[1:]))
    got_tok, worst = [], 0.0
    for i in range(N):
        cos = torch.nn.functional.cosine_similarity(lg, ref_logits[i], dim=0).item()
        worst = max(worst, (lg - ref_logits[i]).abs().max().item())
        got_tok.append(int(lg.argmax()))
        print(f"step {i}: ref {ref_tok[i]} got {got_tok[-1]} logits cos {cos:.6f} max|d| {(lg - ref_logits[i]).abs().max():.4f}", flush=True)
        r = dec(*host.decode_inputs(ref_tok[i], n + i), *kv)   # teacher-forced on the reference tokens
        lg, kv = r[0].float()[0], list(r[1:])
print("tokens equal", got_tok == ref_tok, "worst max|d|", round(worst, 4))
print("ref text:", repr(tok.decode(ref_tok)))
