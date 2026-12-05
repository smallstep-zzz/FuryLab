"""Julia-2 텍스트 결정 경로: NPU 컴파일용 정적 길이 무상태 forward.

입력  : input_ids [1,T] (오른쪽 패딩 허용), last_onehot [1,T] (답을 읽을 위치 one-hot)
출력  : 옵션 로짓 [1,255]
원본 runtime/julia2/trunk.py 의 수식과 같고, 컴파일러가 거부하는 연산만 공개 분해로 바꿨다.
 - solve_triangular -> (I+L)^-1 = Π(I+(-L)^(2^j)) 곱 (L^64=0 이라 6단계로 정확)
 - 어텐션은 마스크 softmax 로 명시, 청크 루프는 정적 전개
"""
import sys, json
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

SRC = Path("/work/julia2/src")
sys.path.insert(0, str(SRC / "runtime"))
from julia2.trunk import Trunk  # noqa: E402

CH = 64


def _rms(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())).type_as(x)


def _rot(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), -1)


def _l2(x):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def tri_consts(n=CH):
    """컴파일 그래프에 bool/arange 연산이 들어가지 않도록 상수를 미리 만든다."""
    idx = torch.arange(n)
    masks, sz = [], 1
    while sz < n:
        blk = idx // sz
        masks.append(((blk[:, None] % 2 == 1) & (blk[None, :] == blk[:, None] - 1)).float())
        sz *= 2
    return torch.stack(masks), torch.eye(n), torch.ones(n, n).tril(-1), torch.ones(n, n).triu(1) * -1e9


def _tri_inv(L, masks, eye):
    """(I+L)^-1, L 엄격 하삼각 [...,n,n]. 블록 재귀 역행렬(전진대입과 같은 안정성), 레벨마다 행렬곱 2회.
    N의 거듭제곱 곱 방식은 실제 데이터에서 상쇄 오차가 커서(2%) 쓰지 않는다."""
    M = L + eye
    inv = eye.expand_as(L)
    for i in range(masks.shape[0]):
        inv = inv - inv @ (M * masks[i]) @ inv
    return inv


class Prep(nn.Module):
    """청크 안 계수: ut(하삼각 상호작용), intra, 감쇠 항."""
    def __init__(self, dk):
        super().__init__()
        self.dk = dk
        tm, te, tl, tu = tri_consts()
        self.register_buffer("low", tl, persistent=False); self.register_buffer("negup", tu, persistent=False)

    def forward(self, q, k, v, g, beta):
        B, T, H, _ = k.shape
        q, k, v, beta, g = [x.transpose(1, 2).float().contiguous() for x in (q, k, v, beta, g)]
        q = _l2(q) * (self.dk ** -0.5); k = _l2(k)
        n = T // CH
        vb = v * beta.unsqueeze(-1); kb = k * beta.unsqueeze(-1)
        q, k, kb, vb = [x.reshape(B, H, n, CH, x.shape[-1]) for x in (q, k, kb, vb)]
        g = g.reshape(B, H, n, CH)
        cum = g.cumsum(3)
        pw = ((cum.unsqueeze(4) - cum.unsqueeze(3)) + self.negup).exp()
        ut = (kb @ k.transpose(-1, -2)) * pw * self.low
        intra = (q @ k.transpose(-1, -2)) * pw
        return q, k, kb, vb, cum, ut, intra


class TriInv(nn.Module):
    def __init__(self):
        super().__init__()
        tm, te, tl, tu = tri_consts()
        self.register_buffer("masks", tm, persistent=False); self.register_buffer("eye", te, persistent=False)

    def forward(self, L):
        return _tri_inv(L, self.masks, self.eye)


class Recur(nn.Module):
    def forward(self, q, k, kb, vb, cum, inv, intra, dv):
        B, H, n = q.shape[0], q.shape[1], q.shape[2]
        new_v = inv @ vb
        k_cum = inv @ (kb * cum.exp().unsqueeze(-1))
        S = torch.zeros(B, H, k.shape[-1], dv, dtype=torch.float32)
        qe = q * cum.exp().unsqueeze(-1)
        ke = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
        cd = cum[..., -1].exp()[..., None, None]
        outs = []
        for i in range(n):
            vn = new_v[:, :, i] - k_cum[:, :, i] @ S
            outs.append(qe[:, :, i] @ S + intra[:, :, i] @ vn)
            S = S * cd[:, :, i] + ke[:, :, i].transpose(-1, -2) @ vn
        return torch.stack(outs, 2).reshape(B, H, n * CH, -1)


class Julia2Text(nn.Module):
    def __init__(self, trunk, T):
        super().__init__()
        assert T % CH == 0
        self.t, self.T = trunk, T
        c = trunk.cfg
        self.eps = c["rms_norm_eps"]
        cos, sin = trunk.rope(torch.arange(T)[None].expand(3, -1))
        self.register_buffer("cos", cos.to(trunk.wdtype), persistent=False)
        self.register_buffer("sin", sin.to(trunk.wdtype), persistent=False)
        self.prep, self.tri, self.rec = Prep(trunk.cfg["linear_key_head_dim"]), TriInv(), Recur()
        self.register_buffer("negcausal", torch.ones(T, T).triu(1) * -1e9, persistent=False)

    def _lin(self, a, x):
        B, T, _ = x.shape
        qkv = a.in_proj_qkv(x).transpose(1, 2)
        z, b, aa = a.in_proj_z(x), a.in_proj_b(x), a.in_proj_a(x)
        y = F.silu(F.conv1d(F.pad(qkv, (a.K - 1, 0)), a.conv1d.weight, None, groups=qkv.shape[1]))
        y = y.transpose(1, 2)
        q, k, v = torch.split(y, [a.key_dim, a.key_dim, a.value_dim], dim=-1)
        q = q.reshape(B, T, -1, a.dk); k = k.reshape(B, T, -1, a.dk); v = v.reshape(B, T, -1, a.dv)
        beta = b.sigmoid()
        g = -a.A_log.float().exp() * F.softplus(aa.float() + a.dt_bias)
        q_, k_, kb, vb, cum, ut, intra = self.prep(q, k, v, g, beta)
        o = self.rec(q_, k_, kb, vb, cum, self.tri(ut), intra, a.dv)  # [1,H,T,Dv] fp32
        # 게이트 RMSNorm은 permute 전(마지막 축이 연속인 레이아웃)에서 계산: permute된 fp32 mean은 ReduceByVe 검증에서 거부됨
        of = o.to(x.dtype).float()
        of = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + a.eps)
        o = (a.norm.weight * of.to(x.dtype)).transpose(1, 2) * F.silu(z.reshape(B, T, a.H, a.dv).float())
        return a.out_proj(o.to(x.dtype).reshape(B, T, -1))

    def _att(self, a, x):
        B, T, _ = x.shape
        qg = a.q_proj(x).view(B, T, -1, a.hd * 2)
        q, gate = torch.chunk(qg, 2, dim=-1); gate = gate.reshape(B, T, -1)
        q = _rms(q.reshape(B, T, a.nh, a.hd), a.q_norm.weight, a.eps).transpose(1, 2)
        k = _rms(a.k_proj(x).view(B, T, a.nkv, a.hd), a.k_norm.weight, a.eps).transpose(1, 2)
        v = a.v_proj(x).view(B, T, a.nkv, a.hd).transpose(1, 2)
        rd = self.cos.shape[-1]; cos, sin = self.cos[None, None], self.sin[None, None]
        q = torch.cat((q[..., :rd] * cos + _rot(q[..., :rd]) * sin, q[..., rd:]), -1)
        k = torch.cat((k[..., :rd] * cos + _rot(k[..., :rd]) * sin, k[..., rd:]), -1)
        r = a.nh // a.nkv
        k = k.unsqueeze(2).expand(-1, -1, r, -1, -1).reshape(B, a.nh, T, a.hd)
        v = v.unsqueeze(2).expand(-1, -1, r, -1, -1).reshape(B, a.nh, T, a.hd)
        s = (q @ k.transpose(-1, -2)) * a.scaling
        o = torch.softmax(s.float() + self.negcausal, -1).to(q.dtype) @ v
        o = o.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(gate)
        return a.o_proj(o)

    def forward(self, input_ids, last_onehot):
        t = self.t
        x = t.embed_tokens(input_ids)
        for L in t.layers:
            h = _rms(x, L.input_layernorm.weight, self.eps)
            h = self._lin(L.linear_attn, h) if L.kind == "linear_attention" else self._att(L.self_attn, h)
            x = x + h
            x = x + L.mlp(_rms(x, L.post_attention_layernorm.weight, self.eps))
        x = _rms(x, t.norm.weight, self.eps)
        hl = (x * last_onehot.unsqueeze(-1).to(x.dtype)).sum(1)
        return t.readout(hl.to(t.readout.weight.dtype))


def load_trunk(wdtype=torch.bfloat16):
    from safetensors import safe_open
    cfg = json.loads((SRC / "config.json").read_text())
    tc = json.loads((SRC / "trunk" / "config.json").read_text())["text_config"]
    tr = Trunk(tc, cfg["readout"]["codes"], "cpu", wdtype)
    f = safe_open(str(SRC / "model.safetensors"), "pt")
    pre = "trunk.language_model."
    sd = {k[len(pre):]: f.get_tensor(k) for k in f.keys() if k.startswith(pre) and not k[len(pre):].startswith("readout.")}
    m, u = tr.load_state_dict(sd, strict=False)
    m = [x for x in m if not x.startswith("readout.")]
    assert not m and not u, (m[:5], u[:5])
    tr.readout.weight.data = f.get_tensor("readout.weight").float(); tr.readout.bias.data = f.get_tensor("readout.bias").float()
    for n, p in tr.named_parameters():
        if not n.startswith("readout.") and p.dtype == torch.float32:
            p.data = p.data.to(wdtype)
    return tr.eval().requires_grad_(False)
