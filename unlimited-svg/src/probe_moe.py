"""Which decode piece explodes in the official SDK compiler? (compile only; assert nodes stripped as coarse_build does)"""
import sys, time
import torch
import torch.nn.functional as F
import furiosa.torch as ft
bf = torch.bfloat16
P = lambda *s: torch.nn.Parameter(torch.randn(*s, dtype=bf) * 0.02, requires_grad=False)


def strip(ep):
    g = ep.graph_module.graph
    for n in list(g.nodes):
        if n.op == "call_function" and str(n.target) == "aten._assert_tensor_metadata.default":
            g.erase_node(n)
    ep.graph_module.recompile()
    return ep


class Moe(torch.nn.Module):
    def __init__(self, mode):
        super().__init__(); self.mode = mode
        self.g = P(64, 1280); self.gu = P(64, 1792, 1280); self.dn = P(64, 1280, 896)

    def gate(self, x):
        s = F.linear(x.float(), self.g.float()).softmax(-1)
        v = s.topk(7, -1)[0]
        return s * torch.clamp((s - (v[:, 5:6] + v[:, 6:]) * 0.5) * 1e30, 0.0, 1.0)

    def forward(self, x):
        if self.mode == "gate":
            return self.gate(x)
        if self.mode == "gather":
            s = F.linear(x.float(), self.g.float()).softmax(-1)
            v, i = s.topk(6, -1)
            g, u = torch.einsum("th,efh->etf", x, self.gu[i[0]]).chunk(2, -1)
            o = torch.einsum("etf,ehf->eth", F.silu(g) * u, self.dn[i[0]])
            return (o.float() * v[0][:, None, None]).sum(0).to(bf)
        w = self.gate(x)
        if self.mode == "dense_einsum":
            g, u = torch.einsum("th,efh->etf", x, self.gu).chunk(2, -1)
            o = torch.einsum("etf,ehf->eth", F.silu(g) * u, self.dn)
            return torch.einsum("te,eth->th", w, o.float()).to(bf)
        if self.mode == "dense_mm":   # experts as plain 2-D matmuls on reshaped weights
            gu = (x @ self.gu.reshape(-1, 1280).t()).reshape(64, 1792)
            g, u = gu.chunk(2, -1)
            h = (F.silu(g) * u) * w[0][:, None].to(bf)                   # gate weight folded before down-proj
            return (h.reshape(1, -1) @ self.dn.permute(0, 2, 1).reshape(-1, 1280))


class Attn(torch.nn.Module):
    def forward(self, q, K, V, mask):
        s = (q @ K.transpose(1, 2)) * 0.088 + mask
        return torch.softmax(s.float(), -1).to(bf) @ V


tests = {m: (Moe(m), (torch.randn(1, 1280, dtype=bf),)) for m in sys.argv[1:] if m != "attn"}
if "attn" in sys.argv[1:]:
    tests["attn"] = (Attn(), (torch.randn(10, 1, 128, dtype=bf), torch.randn(10, 32768, 128, dtype=bf), torch.randn(10, 32768, 128, dtype=bf), torch.zeros(1, 32768, dtype=bf)))
cfg = ft.config.CompilerConfig(implicit_type_casting=True, implicit_type_casting_all_activation=False)
for name, (m, args) in tests.items():
    t = time.time()
    try:
        ft.compiler.compile(strip(torch.export.export(m.eval(), args).run_decompositions()), cfg)
        print(name, "OK", f"{time.time() - t:.0f}s", flush=True)
    except Exception as e:
        msg = str(e)
        i = msg.find("Caused by:")
        print(name, "FAIL", f"{time.time() - t:.0f}s", type(e).__name__, (msg[i:i + 200] if i >= 0 else msg.strip().splitlines()[-1][:200]).replace("\n", " "), flush=True)
