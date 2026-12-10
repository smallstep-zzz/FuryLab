"""Unlimited-SVG language model in a static NPU form: whole prefill and whole decode graphs over a fixed KV.

Host side: token embedding lookup, rotary cos/sin rows, additive masks, greedy argmax.
State: per-layer K and V caches [heads, LMAX, head_dim] (bf16), passed in and returned updated.
Prefill: T tokens, every routed expert runs (dense, weighted by the gate) - no data-dependent shapes.
Decode: 1 token, the top-k experts' weights are gathered in-graph (SDK accepts it; see probe_moe.py).
Math follows modeling_deepseekv2.py (LlamaAttention, DeepseekV2MoE with greedy top-k).
"""
import torch
import torch.nn.functional as F

bf = torch.bfloat16


def rms(x, w, eps):
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return w * h.to(x.dtype)


def rot(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


class Weights(torch.nn.Module):
    """Parameters taken from the HF model; experts stacked per layer as [E, 2F, H] (gate|up) and [E, H, F]."""

    def __init__(self, model):
        super().__init__()
        lm = model.model
        c = lm.config
        self.n, self.nh, self.hd = c.num_hidden_layers, c.num_attention_heads, c.hidden_size // c.num_attention_heads
        self.eps, self.topk = c.rms_norm_eps, c.num_experts_per_tok
        g = lm.layers[1].mlp.gate
        self.norm_topk, self.scale = bool(g.norm_topk_prob), float(g.routed_scaling_factor)
        P = lambda t: torch.nn.Parameter(t.detach().clone(), requires_grad=False)
        self.dense = set()
        for i, L in enumerate(lm.layers):
            a = L.self_attn
            assert a.q_proj.bias is None and getattr(a, "is_causal", True)
            for k in ("q", "k", "v", "o"):
                setattr(self, f"l{i}_{k}", P(getattr(a, k + "_proj").weight))
            setattr(self, f"l{i}_n1", P(L.input_layernorm.weight))
            setattr(self, f"l{i}_n2", P(L.post_attention_layernorm.weight))
            m = L.mlp
            if hasattr(m, "experts"):
                assert m.gate.topk_method == "greedy" and m.gate.scoring_func == "softmax"
                setattr(self, f"l{i}_gate", P(m.gate.weight))
                setattr(self, f"l{i}_gu", P(torch.stack([torch.cat((e.gate_proj.weight, e.up_proj.weight)) for e in m.experts])))
                setattr(self, f"l{i}_dn", P(torch.stack([e.down_proj.weight for e in m.experts])))
                s = m.shared_experts
                setattr(self, f"l{i}_sgu", P(torch.cat((s.gate_proj.weight, s.up_proj.weight))))
                setattr(self, f"l{i}_sdn", P(s.down_proj.weight))
            else:
                self.dense.add(i)
                setattr(self, f"l{i}_sgu", P(torch.cat((m.gate_proj.weight, m.up_proj.weight))))
                setattr(self, f"l{i}_sdn", P(m.down_proj.weight))
        self.norm = P(lm.norm.weight)
        self.head = P(model.lm_head.weight)

    def w(self, i, k):
        return getattr(self, f"l{i}_{k}")

    def mlp(self, x, gu, dn):
        g, u = (x @ gu.t()).chunk(2, -1)
        return (F.silu(g) * u) @ dn.t()

    def gate(self, i, x):
        """-> gate weights fp32 [t, E]: the top-k scores (as DeepseekV2MoE's greedy softmax MoEGate), zero elsewhere.
        The top-k set is a clamp step around the midpoint of the k-th and (k+1)-th scores (no index scatter in the
        graph; exact unless those two tie)."""
        s = F.linear(x.float(), self.w(i, "gate").float()).softmax(-1)
        v = s.topk(self.topk + 1, -1)[0]
        thr = (v[:, self.topk - 1:self.topk] + v[:, self.topk:]) * 0.5
        wfull = s * torch.clamp((s - thr) * 1e30, 0.0, 1.0)
        if self.topk > 1 and self.norm_topk:
            wfull = wfull / (wfull.sum(-1, keepdim=True) + 1e-20)
        return wfull * self.scale

    def ffn(self, i, x, sparse=False):
        """x [t, H] bf16 -> [t, H] bf16"""
        shared = self.mlp(x, self.w(i, "sgu"), self.w(i, "sdn"))
        if i in self.dense:
            return shared
        gu, dn = self.w(i, "gu"), self.w(i, "dn")
        if sparse:   # one token: read only the chosen experts (in-graph top-k + gather)
            s = F.linear(x.float(), self.w(i, "gate").float()).softmax(-1)
            v, idx = s.topk(self.topk, -1)
            if self.topk > 1 and self.norm_topk:
                v = v / (v.sum(-1, keepdim=True) + 1e-20)
            v = v * self.scale
            g, u = torch.einsum("th,efh->etf", x, gu[idx[0]]).chunk(2, -1)
            o = torch.einsum("etf,ehf->eth", F.silu(g) * u, dn[idx[0]])                  # [K, 1, H]
            y = (o.float() * v[0][:, None, None]).sum(0)
        else:        # every expert on every token, weighted by the (sparse) gate
            wfull = self.gate(i, x)
            g, u = torch.einsum("th,efh->etf", x, gu).chunk(2, -1)
            o = torch.einsum("etf,ehf->eth", F.silu(g) * u, dn)                          # [E, t, H]
            y = torch.einsum("te,eth->th", wfull, o.float())
        return y.to(x.dtype) + shared

    def attn(self, i, x, cos, sin, K, V, mask, write):
        """x [t, H]; cos/sin [t, hd]; K/V [nh, LMAX, hd] or None (attend over the t new rows); mask [t, LMAX or t] -> (out, K', V')"""
        t = x.shape[0]
        heads = lambda y: y.view(t, self.nh, self.hd).transpose(0, 1)                 # [nh, t, hd]
        q = rot(heads(x @ self.w(i, "q").t()), cos, sin)
        k = rot(heads(x @ self.w(i, "k").t()), cos, sin)
        v = heads(x @ self.w(i, "v").t())
        K, V = (k, v) if K is None else (write(K, k), write(V, v))
        s = (q @ K.transpose(1, 2)) * self.hd ** -0.5 + mask                            # [nh, t, LMAX]
        p = torch.softmax(s.float(), -1).to(x.dtype)
        o = (p @ V).transpose(0, 1).reshape(t, -1)
        return o @ self.w(i, "o").t(), K, V

    def layer(self, i, x, cos, sin, mask, K, V, write, sparse):
        a, K, V = self.attn(i, rms(x, self.w(i, "n1"), self.eps), cos, sin, K, V, mask, write)
        x = x + a
        return x + self.ffn(i, rms(x, self.w(i, "n2"), self.eps), sparse), K * 1.0, V * 1.0


class Layer(torch.nn.Module):
    """One decoder layer as its own module, so exported nodes carry `layers.<i>` and compile units can cut between layers."""

    def __init__(self, w, i):
        super().__init__()
        self.i = i
        self.__dict__["w"] = w   # shared weights, not a child module (parameters stay registered once, on Weights)

    def forward(self, x, cos, sin, mask, K, V, write, sparse):
        return self.w.layer(self.i, x, cos, sin, mask, K, V, write, sparse)


def run_layers(layers, x, cos, sin, mask, kv, write, sparse):
    out = []
    for L in layers:
        x, K, V = L(x, cos, sin, mask, kv[2 * L.i] if kv else None, kv[2 * L.i + 1] if kv else None, write, sparse)
        out += [K, V]
    return x, out


def logits(w, h):
    return rms(h, w.norm, w.eps) @ w.head.t()


class Prefill(torch.nn.Module):
    """(x [T,H], cos/sin [T,hd], mask [T,T], last one-hot [1,T]) -> (logits [1,V], k0,v0,...,k11,v11 each [nh,T,hd]).
    Attention stays inside the T prompt rows; the host pads k/v into the LMAX caches (Host.caches) for decode."""

    def __init__(self, w):
        super().__init__()
        self.w = w
        self.layers = torch.nn.ModuleList(Layer(w, i) for i in range(w.n))

    def forward(self, x, cos, sin, mask, last):
        h, out = run_layers(self.layers, x, cos, sin, mask, (), None, sparse=False)
        return (logits(self.w, last @ h), *out)


class Decode(torch.nn.Module):
    """(x [1,H], cos/sin [1,hd], mask [1,LMAX], pos int64 [1], K0,V0..) -> (logits [1,V], K0',V0',...)"""

    def __init__(self, w):
        super().__init__()
        self.w = w
        self.layers = torch.nn.ModuleList(Layer(w, i) for i in range(w.n))

    def forward(self, x, cos, sin, mask, pos, *kv):
        write = lambda C, new: C.index_copy(1, pos, new)
        h, out = run_layers(self.layers, x, cos, sin, mask, kv, write, sparse=True)
        return (logits(self.w, h), *out)


class Host:
    """Embedding, rotary rows and masks for a given KV length."""

    def __init__(self, model, lmax):
        lm = model.model
        self.emb, self.lmax = lm.embed_tokens.weight.detach(), lmax
        att = lm.layers[0].self_attn
        dummy = torch.zeros(1, dtype=bf)
        cos, sin = att.rotary_emb(dummy, torch.arange(lmax)[None])
        self.cos, self.sin = cos[0].to(bf), sin[0].to(bf)
        self.n = lm.config.num_hidden_layers
        self.shape = (lm.config.num_attention_heads, lmax, lm.config.hidden_size // lm.config.num_attention_heads)

    def kv(self):
        return [torch.zeros(self.shape, dtype=bf) for _ in range(2 * self.n)]

    def prefill_inputs(self, embeds, T):
        """embeds [n, H] (n <= T) -> Prefill inputs before the caches"""
        n = embeds.shape[0]
        x = torch.zeros(T, embeds.shape[1], dtype=bf)
        x[:n] = embeds
        i = torch.arange(T)
        mask = torch.where(i[None, :] <= i[:, None], 0.0, float("-inf"))
        last = torch.zeros(1, T, dtype=bf)
        last[0, n - 1] = 1
        return x, self.cos[:T], self.sin[:T], mask.to(bf), last

    def caches(self, kv):
        """prefill k/v [nh, T, hd] (any device) -> LMAX caches on the same device, zero beyond T"""
        out = []
        for c in kv:
            z = torch.zeros(self.shape, dtype=bf)
            z[:, :c.shape[1]] = c.to("cpu")
            out.append(z.to(c.device))
        return out

    def decode_inputs(self, token, pos):
        mask = torch.full((1, self.lmax), float("-inf"))
        mask[0, :pos + 1] = 0
        return self.emb[token][None], self.cos[pos:pos + 1], self.sin[pos:pos + 1], mask.to(bf), torch.tensor([pos])
