"""C-token chunk programs for the Qwen4 pack: same math as qwen4_port's single-token programs, several prompt tokens per call."""
import os, torch
import numpy as np
import torch.nn.functional as F
import qwen4_port as P
from qwen4_port import Q, hc, inject, rms, l2, HC, DIM, HD, NQ, NKV, ROT, NV, NK, KD, VD, KS, TOPK, bf, F8

C = int(os.environ.get("FF_C", 32))     # tokens per chunk program
M = int(os.environ.get("FF_M", 8))      # tokens per MoE call (C must be a multiple)


def quads(module, c):
    """q1, q2, q4, ...: the lower-left quadrant of every diagonal block of size 2, 4, 8, ... (and the identity)"""
    i = torch.arange(c); n = 1
    module.par("eye", torch.eye(c)[None].to(bf))        # [1, c, c]: a 2-D constant fused into a bmm fails to compile
    while n < c:
        q = (i[:, None] // (2 * n) == i[None, :] // (2 * n)) & ((i[:, None] // n) % 2 == 1) & ((i[None, :] // n) % 2 == 0)
        module.par(f"q{n}", q[None].to(bf))
        n *= 2


class LinChunk(Q):
    """linear attention for C tokens. The token-by-token recurrence is solved exactly: u = (I+A)^-1 b with A strictly lower triangular.
    The inverse is built by doubling block sizes (T <- T - T A_quadrant T), so every intermediate is itself the inverse of a diagonal block.
    Do not replace it with the power series (I+M)(I+M^2)...: with similar keys its terms reach binomial size and the state blows up in bf16."""
    def __init__(self, W, hcw, int8, c=C):
        super().__init__()
        self._i8 = set(); self.c = c
        for k in ("qkv", "z", "o"):
            self.put(k, W[k], int8)
        for k in ("a", "b", "A", "dt", "cw", "nw"):
            self.par(k, W[k])
        for k, v in hcw.items():
            self.par(k, v)
        sel = torch.zeros(NV, NK); sel[torch.arange(NV), torch.arange(NV) // 2] = 1.0
        self.par("sel", sel.to(bf))
        i = torch.arange(c)
        self.par("cum", (i[:, None] <= i[None, :]).to(bf))     # x @ cum = running sum
        quads(self, c)
        self.par("inc", (i[:, None] >= i[None, :]).to(bf))

    def forward(self, h, cst, S):
        qq, kk, vv, beta, g, z, inj, cst2 = self.pre(h, cst)
        o, S = self.core(qq, kk, vv, beta, g, S)
        return self.post(h, o, z, inj), cst2, S

    def pre(self, h, cst):
        c = self.c
        x, inj = hc(h, self.p_hn, self.p_hd, self.p_hu, self.p_hb, bf)
        mq = (x @ self.w("qkv").t()).t().contiguous()
        xp = torch.cat([cst, mq], 1)
        cw = self.p_cw.squeeze(1)
        conv = F.silu(sum(cw[:, k:k + 1] * xp[:, k:k + c].contiguous() for k in range(KS))).t().contiguous()
        qq, kk, vv = conv.split([NK * KD, NK * KD, NV * VD], -1)
        qq = torch.einsum("vn,tnd->vtd", self.p_sel, qq.reshape(c, NK, KD))
        kk = torch.einsum("vn,tnd->vtd", self.p_sel, kk.reshape(c, NK, KD))
        vv = vv.reshape(c, NV, VD).transpose(0, 1).contiguous()
        qq = l2(qq) / KD ** 0.5; kk = l2(kk)
        beta = torch.sigmoid(x @ self.p_b.t()).t().contiguous()                              # [V, c]
        g = (-self.p_A.float().exp() * F.softplus(x @ self.p_a.t() + self.p_dt)).to(bf).t().contiguous()
        z = (x @ self.w("z").t()).reshape(c, NV, VD)
        return qq * 1.0, kk * 1.0, vv * 1.0, beta * 1.0, g * 1.0, z * 1.0, inj * 1.0, xp[:, c:] * 1.0

    def core(self, qq, kk, vv, beta, g, S):
        c = self.c
        cg = g @ self.p_cum                                                           # [V, c]
        diff = cg[:, :, None] - cg[:, None, :]
        D = torch.exp(torch.clamp(diff, max=0.0)) * self.p_inc                        # decay from j to i (j <= i)
        d = torch.exp(cg)[:, :, None]                                                 # decay from the incoming state
        # factors go onto the keys before the bmm: fused behind it, the compiler rejects the 5-input einsum
        u = beta[:, :, None] * vv - torch.bmm(kk * (beta[:, :, None] * d), S)
        A = beta[:, :, None] * D * torch.bmm(kk, kk.transpose(1, 2))                  # only its quadrants below the diagonal are read
        T = self.p_eye - A * self.p_q1             # blocks of 2 need no product (and a product with the identity fails to compile)
        n = 2
        while n < c:
            T = T - torch.bmm(torch.bmm(T, A * getattr(self, f"p_q{n}")), T)
            n *= 2
        u = torch.bmm(T, u)
        o = torch.bmm(qq * d, S) + torch.bmm(D * torch.bmm(qq, kk.transpose(1, 2)), u)
        last = D[:, self.c - 1, :][:, :, None]                                             # decay from j to the last token
        S = d[:, self.c - 1:self.c, :] * S + torch.bmm(kk.transpose(1, 2), last * u)
        return o * 1.0, S * 1.0

    def post(self, h, o, z, inj):
        o = o.transpose(0, 1)
        o = o * torch.rsqrt(o.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(bf) * self.p_nw
        y = (o * torch.sigmoid(z)).reshape(self.c, NV * VD) @ self.w("o").t()
        return inject(h, y, inj)


class LinPre(LinChunk):
    """linear attention chunk 1/3: projections, conv, decay inputs (LinChunk split where the one-graph compile ran out of memory)"""
    def __init__(self, W, hcw, int8, c=C):
        Q.__init__(self); self._i8 = set(); self.c = c
        for k in ("qkv", "z"):
            self.put(k, W[k], int8)
        for k in ("a", "b", "A", "dt", "cw"):
            self.par(k, W[k])
        for k, v in hcw.items():
            self.par(k, v)
        sel = torch.zeros(NV, NK); sel[torch.arange(NV), torch.arange(NV) // 2] = 1.0
        self.par("sel", sel.to(bf))

    forward = LinChunk.pre


class LinCore(LinChunk):
    """2/3: the recurrence, no weights, one program for every linear layer"""
    def __init__(self, W=None, c=C):
        Q.__init__(self); self._i8 = set(); self.c = c
        i = torch.arange(c)
        self.par("cum", (i[:, None] <= i[None, :]).to(bf))
        quads(self, c)
        self.par("inc", (i[:, None] >= i[None, :]).to(bf))

    forward = LinChunk.core


class LinPost(LinChunk):
    """3/3: gated norm, output projection, residual injection"""
    def __init__(self, W, hcw, int8, c=C):
        Q.__init__(self); self._i8 = set(); self.c = c
        self.put("o", W["o"], int8)
        self.par("nw", W["nw"])

    forward = LinChunk.post


class MoeChunk(Q):
    """the MoE of one layer for M tokens: each token reads only its own TOPK experts"""
    def __init__(self, W, hcw, int8, m=M):
        super().__init__()
        self._i8 = set(); self.m = m
        self.put("gu", W["gu"], int8); self.put("dn", W["dn"], int8)
        for k in ("gate", "sg", "su", "sd", "seg"):
            self.par(k, W[k])
        for k, v in hcw.items():
            self.par(k, v)

    def forward(self, h):
        m = self.m
        x, inj = hc(h, self.p_hn, self.p_hd, self.p_hu, self.p_hb, bf)
        probs = F.softmax((x @ self.p_gate.t()).float(), dim=-1)
        v, i = probs.topk(TOPK, -1)
        idx = i.reshape(-1)
        wv = (v / v.sum(-1, keepdim=True)).to(bf)                                     # [m, K]
        def sel(name):
            if name in self._i8:
                return self._buffers["q_" + name][idx].to(bf) * getattr(self, "s_" + name)[idx][..., None]
            return getattr(self, "w_" + name)[idx]
        xr = x[:, None, :].expand(m, TOPK, DIM).reshape(m * TOPK, 1, DIM)
        g, u = torch.bmm(xr, sel("gu").transpose(1, 2)).chunk(2, -1)
        o = torch.bmm(F.silu(g) * u, sel("dn").transpose(1, 2)).reshape(m, TOPK, DIM)
        y = torch.bmm(wv[:, None, :], o).reshape(m, DIM)
        s = (F.silu(x @ self.p_sg.t()) * (x @ self.p_su.t())) @ self.p_sd.t()
        y = y + torch.sigmoid(x @ self.p_seg.t()) * s
        return inject(h, y, inj)


class AttnPre(Q):
    """full attention 1/3 for C tokens: queries grouped per KV head, new keys/values quantized exactly as the single-token path stores them"""
    def __init__(self, W, hcw, int8, c=C):
        super().__init__()
        self._i8 = set(); self.c = c
        for k in ("q", "k", "v"):
            self.put(k, W[k], int8)
        for k in ("qn", "kn"):
            self.par(k, W[k])
        for k, v in hcw.items():
            self.par(k, v)

    def forward(self, h, cos, sin):
        c = self.c
        x, _ = hc(h, self.p_hn, self.p_hd, self.p_hu, self.p_hb, bf)
        qg = (x @ self.w("q").t()).reshape(c, NQ, 2 * HD)
        qh, gate = qg[:, :, :HD].contiguous(), qg[:, :, HD:].contiguous()
        qh = P._rope(rms(qh, self.p_qn), cos[:, None, :], sin[:, None, :])
        kn = (x @ self.w("k").t()).reshape(c, NKV, HD)
        kn = P._rope(rms(kn, self.p_kn), cos[:, None, :], sin[:, None, :])
        vn = (x @ self.w("v").t()).reshape(c, NKV, HD)
        kq, ksn = q8rows(kn); vq, vsn = q8rows(vn)
        qh = qh.reshape(c, NKV, NQ // NKV, HD).transpose(0, 1).contiguous().reshape(NKV, c * NQ // NKV, HD)
        return qh * 1.0, gate.reshape(c, NQ * HD) * 1.0, kq, vq, ksn, vsn


def q8rows(r):
    """r [c, NKV, HD] -> (fp8 rows, scales [c, NKV, 1]); same rule as qwen4_port._q8row"""
    s = (r.float().abs().amax(-1, keepdim=True) / 448).clamp_min(1e-8).to(bf)
    sf = (s @ torch.ones(1, HD, dtype=bf)).float()
    return (r.float() / sf).to(F8), s


class AttnScan(Q):
    """full attention 2/3: partial softmax of the grouped queries over one KV chunk (read only). mask [1, 1 or queries, ch]"""
    def __init__(self, W=None):
        super().__init__()
        self._i8 = set()
        self.par("dummy", torch.zeros(1, dtype=bf))

    def forward(self, qh, mask, Kc, Vc, Ksc, Vsc):
        ks = Ksc[..., 0].t()[:, None, :]; vs = Vsc[..., 0].t()[:, None, :]
        sc = (torch.einsum("gnd,lgd->gnl", qh, Kc.float().to(bf)) * ks * (HD ** -0.5) + mask).float()
        m = sc.amax(-1, keepdim=True)
        pe = torch.exp(sc - m)
        o = torch.einsum("gnl,lgd->gnd", (pe.to(bf) * vs), Vc.float().to(bf))
        return m, pe.sum(-1, keepdim=True), o.float()


class AttnScanQ(AttnScan):
    """AttnScan with one mask row per query (QSA selection); a separate class so it gets its own compiled program"""


class QsaKeys(Q):
    """QSA indexer for C tokens (chunk starts on a multiple of C): the queries and the C/4 finished block keys"""
    def __init__(self, W, hcw, int8, c=C):
        super().__init__()
        self._i8 = set(); self.c = c
        for k in ("iqk", "iqn", "ikn"):
            self.par(k, W[k])
        for k, v in hcw.items():
            self.par(k, v)

    def forward(self, h, cos, sin, bc, bs):
        c = self.c; H, D, R = P.IDX_H, P.IDX_D, P.IDX_RATIO
        x, _ = hc(h, self.p_hn, self.p_hd, self.p_hu, self.p_hb, bf)
        iqk = x @ self.p_iqk.t()
        iq = P._rope(rms(iqk[:, :H * D].contiguous().reshape(c, H, D), self.p_iqn), cos[:, None, :], sin[:, None, :])
        keys = iqk[:, H * D:].contiguous().reshape(c // R, R, D)
        rows = P._rope(rms(keys.float().mean(1).to(bf), self.p_ikn), bc, bs)
        return iq * 1.0, rows * 1.0


class QsaWrite(Q):
    """store the C/4 new block keys of a KV chunk's key cache (aligned, so one row block is selected)"""
    def __init__(self, W=None, c=C):
        super().__init__()
        self._i8 = set(); self.c = c
        self.par("dummy", torch.zeros(1, dtype=bf))

    def forward(self, bm, rows, KB):
        n = self.c // P.IDX_RATIO; nb = KB.shape[0]
        return torch.where(bm, rows[None], KB.reshape(nb // n, n, KB.shape[1])).reshape(KB.shape)


class QsaScore(Q):
    """block scores of C queries over the three key-cache chunks -> [c, nb] float32. The top-k is taken on the host (qsa_keep):
    topk over [16, 24576] inside the graph needed more than 80 GiB to compile."""
    def __init__(self, W=None, c=C):
        super().__init__()
        self._i8 = set(); self.c = c
        self.par("dummy", torch.zeros(1, dtype=bf))

    def forward(self, iq, *kbs):
        c, H = self.c, P.IDX_H
        KB = torch.cat(kbs)
        sc = torch.relu(iq.float().reshape(c * H, P.IDX_D) @ KB.float().t())
        return sc.reshape(c, H, KB.shape[0]).sum(1) / P.IDX_D ** 0.5


def qsa_keep(sc, bvalid):
    """host: keep the best IDX_BUDGET/4 complete blocks of each query (ties kept) -> [c, nb] bf16"""
    n = int(bvalid.sum(1).max())                      # blocks complete for the last query: nothing after them can be kept
    k = P.IDX_BUDGET // P.IDX_RATIO
    keep = torch.zeros(sc.shape, dtype=bf)
    if n:
        part = torch.where(bvalid[:, :n], sc[:, :n], torch.full_like(sc[:, :n], -1e30)).numpy()
        thr = torch.from_numpy(np.partition(part, n - min(k, n), axis=1)[:, n - min(k, n)].copy())
        keep[:, :n] = ((torch.from_numpy(part) >= thr[:, None]) & bvalid[:, :n]).to(bf)
    return keep


class QsaMask(Q):
    """token mask of one KV chunk from its block flags: keep [c, sb], tail / old [c, ch] (bf16) -> [1, c*8, ch]"""
    def __init__(self, W=None, c=C):
        super().__init__()
        self._i8 = set(); self.c = c
        self.par("dummy", torch.zeros(1, dtype=bf))

    def forward(self, keep, tail, old):
        c, R, g = self.c, P.IDX_RATIO, NQ // NKV
        ch = tail.shape[1]
        k = keep[:, :, None].expand(c, keep.shape[1], R).reshape(c, ch)
        m = old + (1.0 - torch.clamp(k + tail, max=1.0)) * (-1e4)
        return m[:, None, :].expand(c, g, ch).reshape(1, c * g, ch) * 1.0


def qsa_host(s0, c, length):
    """host inputs for the chunk starting at s0 over `length` KV positions: bvalid [c, nb] bool, tail [c, L] and old [1, L] bf16"""
    R = P.IDX_RATIO
    last = s0 + torch.arange(c)[:, None]                                              # position of each query
    bvalid = torch.arange(length // R)[None, :] * R + R - 1 <= last
    pos = torch.arange(length)[None, :]
    tail = ((pos <= last) & (pos // R * R + R - 1 > last)).to(bf)
    old = torch.where(pos < s0, 0.0, -1e4).to(bf)
    return bvalid, tail, old


def qsa_self(keep, s0, c, tail):
    """host: mask of the chunk's own keys [1, c*8, c] from the kept-block flags (causality is added by the caller's mask)"""
    R, g = P.IDX_RATIO, NQ // NKV
    k = keep[:, s0 // R:(s0 + c) // R][:, :, None].expand(c, c // R, R).reshape(c, c)
    last = s0 + torch.arange(c)[:, None]
    pos = s0 + torch.arange(c)[None, :]
    vis = (((k > 0.5) | (tail[:, s0:s0 + c] > 0.5)) & (pos <= last))
    return torch.where(vis, 0.0, -1e4).to(bf)[:, None, :].expand(c, g, c).reshape(1, c * g, c).contiguous()


class AttnSelf(Q):
    """full attention 3a: attention over the chunk's own new keys (causal, plus whatever the mask removes) -> partial softmax"""
    def __init__(self, W=None):
        super().__init__()
        self._i8 = set()
        self.par("dummy", torch.zeros(1, dtype=bf))

    def forward(self, qh, kq, vq, ksn, vsn, mask):
        K = (kq.float() * ksn.float()).to(bf).transpose(0, 1).contiguous()          # [NKV, c, HD], the values the KV cache holds
        V = (vq.float() * vsn.float()).to(bf).transpose(0, 1).contiguous()
        sc = (torch.bmm(qh, K.transpose(1, 2)) * (HD ** -0.5) + mask).float()        # mask [1, c*g, c]
        m = sc.amax(-1, keepdim=True)
        pe = torch.exp(sc - m)
        return m, pe.sum(-1, keepdim=True), torch.bmm(pe.to(bf), V).float()


class AttnMerge(Q):
    """full attention 3b: merge two partial softmaxes (applied once per KV chunk; merging all of them in one graph ran out of compiler memory)"""
    def __init__(self, W=None):
        super().__init__()
        self._i8 = set()
        self.par("dummy", torch.zeros(1, dtype=bf))

    def forward(self, m1, l1, o1, m2, l2_, o2):
        M_ = torch.maximum(m1, m2)
        w1, w2 = torch.exp(m1 - M_), torch.exp(m2 - M_)
        return M_, w1 * l1 + w2 * l2_, w1 * o1 + w2 * o2


class AttnPost(Q):
    """full attention 3c: normalize, output gate and projection, residual injection"""
    def __init__(self, W, hcw, int8, c=C):
        super().__init__()
        self._i8 = set(); self.c = c
        self.put("o", W["o"], int8)
        for k, v in hcw.items():
            self.par(k, v)

    def forward(self, h, gate, den, num):
        c = self.c; g = NQ // NKV
        o = (num / den).to(bf).reshape(NKV, c, g, HD).transpose(0, 1).contiguous().reshape(c, NQ * HD)
        _, inj = hc(h, self.p_hn, self.p_hd, self.p_hu, self.p_hb, bf)
        y = (o * torch.sigmoid(gate)) @ self.w("o").t()
        return inject(h, y, inj)


class KVWrite(Q):
    """write C new fp8 rows into a KV chunk; the start is a multiple of C, so one block of C rows is selected (leading-axis broadcast)"""
    def __init__(self, W=None, c=C):
        super().__init__()
        self._i8 = set(); self.c = c
        self.par("dummy", torch.zeros(1, dtype=bf))

    def forward(self, bm, kq, vq, ksn, vsn, Kc, Vc, Ksc, Vsc):
        c = self.c; ch = Kc.shape[0]; b = ch // c
        w4 = lambda new, old: torch.where(bm, new[None], old.reshape(b, c, *old.shape[1:])).reshape(old.shape)
        return w4(kq, Kc), w4(vq, Vc), w4(ksn, Ksc), w4(vsn, Vsc)


def check_qsa(c, hcw):
    """QSA selection for a chunk must equal the single-token indexer for every query in it (small budget so that selection is active)"""
    r = lambda *s: torch.randn(*s) * 0.02
    P.IDX_BUDGET, P.KVW, P.LMAX = 16, "index", 128
    nb, L = 32, 128
    W = dict(iqk=r(P.IDX_H * P.IDX_D + P.IDX_D, DIM), iqn=r(P.IDX_D), ikn=r(P.IDX_D))
    one, keys, write, score, maskp = P.QSAIndex(W, hcw, False), QsaKeys(W, hcw, False, c), QsaWrite(None, c), QsaScore(None, c), QsaMask(None, c)
    n = 96
    h = torch.randn(n, 8192); ang = r(n, ROT) * 50; bang = r(nb, ROT) * 50
    IK, ref = torch.zeros(L, P.IDX_D), []
    for t in range(n):
        mask = torch.full((1, L), -1e4); mask[0, :t + 1] = 0
        mo, IK = one(h[t:t + 1], IK, torch.tensor([t]), mask, ang[t:t + 1].cos(), ang[t:t + 1].sin(), bang.cos(), bang.sin())
        ref.append(mo)
    ref = torch.cat(ref)
    KB, diff = torch.zeros(nb, P.IDX_D), 0
    for s0 in range(0, n, c):
        a, bb = ang[s0:s0 + c], bang[s0 // 4:(s0 + c) // 4]
        iq, rows = keys(h[s0:s0 + c], a.cos(), a.sin(), bb.cos(), bb.sin())
        bm = torch.zeros(nb // (c // 4), 1, 1, dtype=torch.bool); bm[s0 // c] = True
        KB = write(bm, rows, KB)
        bvalid, tail, old = qsa_host(s0, c, L)
        keep = qsa_keep(score(iq, KB), bvalid)
        full = maskp(keep, tail, old.expand(c, L))[0, ::NQ // NKV].clone()     # one row per query token, old positions only
        full[:, s0:s0 + c] = qsa_self(keep, s0, c, tail)[0, ::NQ // NKV]
        diff += int(((full == 0) != (ref[s0:s0 + c] == 0)).sum())     # blocked is -1e4 or -2e4: compare visibility
    print("qsa mask entries differing:", diff, "of", ref.numel(), "(selected tokens per query:", int((ref[-1] == 0).sum()), ")")
    assert diff == 0


def check_attn(c, hcw):
    """full attention: 2 prompt chunks of c tokens over a 2-chunk fp8 KV must equal the single-token pre/chunk/post path"""
    r = lambda *s: torch.randn(*s) * 0.02
    ch = 2 * c; F_ = torch.float32
    W = dict(q=r(NQ * 2 * HD, DIM), k=r(NKV * HD, DIM), v=r(NKV * HD, DIM), o=r(DIM, NQ * HD), qn=r(HD), kn=r(HD))
    pre1, one, post1 = P.FA8Pre(W, hcw, False), P.FA8Chunk(), P.FA8Post(W, hcw, False)
    zkv = lambda: [torch.zeros(ch, NKV, HD, dtype=F8), torch.zeros(ch, NKV, HD, dtype=F8), torch.zeros(ch, NKV, 1), torch.zeros(ch, NKV, 1)]
    n = 2 * c + c       # crosses into the second KV chunk
    h = torch.randn(n, 8192); ang = r(n, ROT) * 50; cos, sin = ang.cos(), ang.sin()
    st, ref = [zkv(), zkv()], []
    for t in range(n):
        qh, gate, kq, vq, ksn, vsn = pre1(h[t:t + 1], cos[t:t + 1], sin[t:t + 1])
        parts = []
        for j in range(t // ch + 1):
            wl = torch.zeros(ch, 1, 1, dtype=torch.bool); mask = torch.full((1, ch), -1e4); mask[0, :max(0, min(ch, t + 1 - j * ch))] = 0
            if j == t // ch:
                wl[t % ch] = True
            res = one(qh, kq, vq, ksn, vsn, wl, mask, *st[j])
            parts.append(res[:3]); st[j] = list(res[3:])
        ref.append(post1(h[t:t + 1], gate, *[p[i] for i in range(3) for p in parts]))
    ref = torch.cat(ref)
    pre, scan, post, write = AttnPre(W, hcw, False, c), AttnScan(), AttnPost(W, hcw, False, c), KVWrite(None, c)
    own, merge = AttnSelf(), AttnMerge()
    st2, got = [zkv(), zkv()], []
    for s0 in range(0, n, c):
        qh, gate, kq, vq, ksn, vsn = pre(h[s0:s0 + c], cos[s0:s0 + c], sin[s0:s0 + c])
        parts = []
        for j in range((s0 + ch - 1) // ch):
            mask = torch.full((1, 1, ch), -1e4); mask[0, 0, :max(0, min(ch, s0 - j * ch))] = 0
            parts.append(scan(qh, mask, *st2[j]))
        causal = torch.where(torch.arange(c)[None, :] <= torch.arange(c).repeat_interleave(NQ // NKV)[:, None], 0.0, -1e4)[None]
        if not parts:
            parts = [(torch.full((NKV, c * NQ // NKV, 1), -3e4), torch.zeros(NKV, c * NQ // NKV, 1), torch.zeros(NKV, c * NQ // NKV, HD))]
        acc = own(qh, kq, vq, ksn, vsn, causal)
        for p_ in parts:
            acc = merge(*acc, *p_)
        got.append(post(h[s0:s0 + c], gate, acc[1], acc[2]))
        j = s0 // ch; bm = torch.zeros(ch // c, 1, 1, 1, dtype=torch.bool); bm[(s0 % ch) // c] = True
        st2[j] = list(write(bm, kq, vq, ksn, vsn, *st2[j]))
    got = torch.cat(got)
    e = float((got - ref).abs().max() / ref.abs().max())
    # KV cache: the same values up to float rounding in the batched matmul (a rare 1-step difference in fp8)
    off = sum(int(((a.float() - b.float()).abs() > 1e-6 * a.float().abs()).sum()) for x, y in zip(st, st2) for a, b in zip(x, y))
    print("attn rel err %.2e, kv entries off %d" % (e, off)); assert e < 1e-3 and off <= 8


def check_stability(c=C, blocks=20):
    """bf16 recurrence with one repeated key and strong update gates (what repetitive text gives) must track the float32 token loop"""
    torch.manual_seed(1)
    kk = l2(torch.randn(NV, 1, KD)).expand(NV, c, KD).contiguous() + 0.01 * torch.randn(NV, c, KD)
    kk = l2(kk); qq = kk / KD ** 0.5
    core = LinCore(None, c)
    for name, b in core.named_parameters():
        b.data = b.data.to(bf)
    S, ref = torch.zeros(NV, KD, VD, dtype=bf), torch.zeros(NV, KD, VD)
    for _ in range(blocks):
        vv = torch.randn(NV, c, VD); beta = 0.9 + 0.1 * torch.rand(NV, c); g = -0.001 * torch.rand(NV, c)
        _, S = core.core(qq.to(bf), kk.to(bf), vv.to(bf), beta.to(bf), g.to(bf), S)
        for t in range(c):
            ref = ref * g[:, t].exp()[:, None, None]
            k = kk[:, t]
            read = torch.bmm(k[:, None, :], ref).squeeze(1)
            ref = ref + k[:, :, None] * ((vv[:, t] - read) * beta[:, t:t + 1])[:, None, :]
    e = float((S.float() - ref).norm() / ref.norm())
    print("lin bf16 repeated-key rel err %.2e, |state| %.2f vs %.2f" % (e, float(S.float().abs().max()), float(ref.abs().max())))
    assert e < 0.05


def check(c=8, m=4):
    """CPU, fp32, random weights: the chunk modules must equal the single-token modules run token by token"""
    check_stability()
    P.bf = torch.float32; globals()["bf"] = torch.float32
    torch.manual_seed(0)
    r = lambda *s: torch.randn(*s) * 0.02
    hcw = dict(hn=r(8192), hd=r(64, 8192), hu=r(8192, 64), hb=r(HC, 8192))
    W = dict(qkv=r(8192, DIM), z=r(4096, DIM), o=r(DIM, 4096), a=r(NV, DIM), b=r(NV, DIM), A=r(NV), dt=r(NV), cw=r(8192, 1, KS), nw=r(VD))
    h = torch.randn(c, 8192); cst = r(8192, 3); S = r(NV, KD, VD)
    one = P.LinAttn(W, hcw, False)
    out, cs, s = [], cst, S
    for t in range(c):
        y, cs, s = one(h[t:t + 1], cs, s); out.append(y)
    y2, cs2, s2 = LinChunk(W, hcw, False, c)(h, cst, S)
    err = lambda a, b: float((a - b).abs().max() / b.abs().max())
    print("lin  rel err: out %.2e conv %.2e state %.2e" % (err(y2, torch.cat(out)), err(cs2, cs), err(s2, s)))
    assert err(y2, torch.cat(out)) < 1e-4 and err(s2, s) < 1e-4
    Wm = dict(gu=r(16, 64, DIM), dn=r(16, DIM, 32), gate=r(16, DIM), sg=r(32, DIM), su=r(32, DIM), sd=r(DIM, 32), seg=r(1, DIM))
    Wm["dn"] = r(16, DIM, 32)
    one = P.MoeSparse(Wm, hcw, False)
    a = torch.cat([one(h[t:t + 1]) for t in range(m)]); b = MoeChunk(Wm, hcw, False, m)(h[:m])
    print("moe  rel err %.2e" % err(b, a)); assert err(b, a) < 1e-4
    check_qsa(c, hcw)
    check_attn(c, hcw)
    print("OK")


if __name__ == "__main__":
    check()
