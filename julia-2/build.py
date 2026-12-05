import sys, time, json, torch
sys.path.insert(0,"/work/julia2")
import julia2_npu as J
from julia2 import prompt as P, Tokenizer
from pathlib import Path
from tplmachine.coarse_export import build_whole
T=int(sys.argv[1]); out=Path(sys.argv[2])
tr=J.load_trunk(torch.bfloat16); tr.readout.to(torch.bfloat16)
tok=Tokenizer(J.SRC/"tokenizer")
class W(torch.nn.Module):
    def __init__(s,m):super().__init__();s.m=m
    def forward(s,ids,oh):return s.m(ids,oh)
def case(state,qt,ins,opts):
    ids=tok.encode(P.render(state,qt,ins,opts));n=len(ids);assert n<=T
    x=torch.zeros(1,T,dtype=torch.long);x[0,:n]=torch.tensor(ids);oh=torch.zeros(1,T,dtype=torch.bfloat16);oh[0,n-1]=1
    return (x,oh)
cases={"a":case({"ticket":"I was charged twice for my subscription and want a refund."},"choice","Which team should handle this ticket?",[("billing","Payments: charges, refunds, invoices"),("tech","Technical support: login, app errors")]),
       "b":case("Customer reports the app crashes on login after the update.","noul","Is this urgent?",P.options_for({"type":"noul"}))}
t=time.time()
code=build_whole(W(J.Julia2Text(tr,T)),cases,out)
print(json.dumps({"code":code,"seconds":round(time.time()-t,1)}),flush=True)
