import sys, json, hashlib, torch
sys.path.insert(0,"/work/julia2")
torch.set_num_threads(8)
import julia2_npu as J
from julia2 import prompt as P
from julia2 import Tokenizer
from pathlib import Path
dt = torch.float32 if sys.argv[1]=="fp32" else torch.bfloat16
tr = J.load_trunk(dt); tr.wdtype = dt
tok = Tokenizer(J.SRC/"tokenizer")
qs = [("choice","Which team should handle this ticket?",[("billing","Payments: charges, refunds, invoices"),("tech","Technical support: login, app errors")]),
      ("noul","Is this risky?",P.options_for({"type":"noul"}))]
state = {"ticket":"I was charged twice for my subscription this month and want a refund.","amount":29.9}
T=int(sys.argv[2]); m = J.Julia2Text(tr,T).eval()
for qt,ins,opts in qs:
    ids = tok.encode(P.render(state,qt,ins,opts)); n=len(ids); assert n<=T,(n,T)
    x = torch.zeros(1,T,dtype=torch.long); x[0,:n]=torch.tensor(ids)
    oh = torch.zeros(1,T); oh[0,n-1]=1
    with torch.inference_mode():
        a = m(x,oh)[0,:len(opts)]
        emb = tr.embed_tokens(torch.tensor([ids])).to(dt)
        b = tr.forward_embeds(emb, torch.tensor([n-1]))[0,:len(opts)]
    cos = torch.nn.functional.cosine_similarity(a,b,dim=0).item()
    print(qt,n,"cos",cos,"maxabs",(a-b).abs().max().item(),a.softmax(0).tolist(),b.softmax(0).tolist())
