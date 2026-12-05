# SPDX-License-Identifier: Apache-2.0
"""Gated-delta chunk core (Prep/TriInv), identical to the module verified in the Julia-2 T=128 build."""
import torch
import torch.nn as nn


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


