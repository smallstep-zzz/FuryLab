"""Qwen4-35B-A3B decode on ONE RNGD NPU following a FuryFast quantization plan (bench/qwen4_plan42.json).
Every decoder layer = two NPU programs (attention half, MLP half), one token at a time, state (conv/recurrent/KV) kept on the device.
Weights stream from the public HF repo by HTTP range, are quantized in memory (int8 per output channel for planned layers) and sent to the NPU.
Host does: token embedding, n-gram hash + row lookup + PLE (layer 1), argmax. Same compiled program is reused for all layers of one type.
Limits (shortcuts): context <= LMAX tokens, dense causal attention (QSA indexer is exact only up to 2048 tokens), MoE computes all 256 experts
per token (dense-masked), greedy decoding, prefill is token by token.
usage: qwen4_port.py "prompt" [new_tokens=16] [layers=40]"""
import json, os, threading, struct, sys, tempfile, time, math, urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import numpy as np
import torch
import torch.nn.functional as F

REVISION = "849378c8db0d4537b7c6731738147378729d8920"
REPO = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/" + REVISION + "/"
LM = "model.language_model."
HC, DIM, HD, NQ, NKV, ROT, NV, NK, KD, VD, KS, TOPK, E_N = 4, 2048, 256, 16, 2, 64, 32, 16, 128, 128, 4, 8, 256
LMAX = int(os.environ.get("LMAX", 128))
ATT8 = os.environ.get("FF_ATT8", "0") == "1"    # int8 (per output channel) for the attention / linear-attention projections
HEAD8 = os.environ.get("FF_HEAD8", "0") == "1"  # int8 lm_head
KVW = os.environ.get("KVW", "index")   # how one KV slot is written: "index" = index_copy at the position, "onehot" = rewrite the whole cache (packs built before 2026-12-06)
EOS = 248044
bf = torch.bfloat16
torch.set_num_threads(8)
LOG = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

# ---------------------------------------------------------------- HF range reads
_idx = {}   # weight index, fetched on first use: importing this module (packaged runtime) must not touch the network
_hdr = {}


def _get(shard, rng, tries=6):
    for i in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(REPO + shard, headers={"Range": rng}), timeout=600).read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def _header(shard):
    if shard not in _hdr:
        n = struct.unpack("<Q", _get(shard, "bytes=0-7"))[0]
        _hdr[shard] = (n, json.loads(_get(shard, f"bytes=8-{7 + n}")))
    return _hdr[shard]


ART = os.environ.get("FF_ART", "/root/.cache/furyfast/art")   # compile artifacts (build time only)
SRC_CACHE = os.environ.get("FF_SRC_CACHE", "/root/.cache/furyfast/src/qwen4-35b-a3b")   # persistent source cache (nvme); "" disables


def _cached(key, loader):
    """raw bf16 bytes cached on disk; atomic rename so a killed run never leaves a partial file."""
    if not SRC_CACHE:
        return loader()
    path = os.path.join(SRC_CACHE, key.replace("/", "_"))
    if os.path.exists(path):
        return open(path, "rb").read()
    raw = loader()
    os.makedirs(SRC_CACHE, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    open(tmp, "wb").write(raw)
    os.replace(tmp, path)
    return raw


def _locate(name):
    """-> (shard file, absolute byte range [a, b), shape) of one tensor in the pinned repo"""
    if not _idx:
        _idx.update(json.loads(urllib.request.urlopen(REPO + "model.safetensors.index.json", timeout=60).read())["weight_map"])
    shard = _idx[name]
    n, h = _header(shard)
    a, b = h[name]["data_offsets"]
    return shard, 8 + n + a, 8 + n + b, h[name]["shape"]


def fetch(name, rows=None):
    shard, a, b, shape = _locate(name)
    if rows is None:
        raw = _cached(name, lambda: _get(shard, f"bytes={a}-{b - 1}"))
        return torch.frombuffer(bytearray(raw), dtype=bf).reshape(shape)
    rb = (b - a) // shape[0]
    full = os.path.join(SRC_CACHE, name.replace("/", "_")) if SRC_CACHE else ""
    if full and os.path.exists(full):             # whole tensor already on local disk: read just the rows (page cache makes repeats free)
        with open(full, "rb") as f:
            out = []
            for r in rows:
                f.seek(r * rb); out.append(torch.frombuffer(bytearray(f.read(rb)), dtype=bf))
        return torch.stack(out)
    out = [torch.frombuffer(bytearray(_cached(f"{name}@{r}", lambda r=r: _get(shard, f"bytes={a + r * rb}-{a + (r + 1) * rb - 1}"))), dtype=bf) for r in rows]
    return torch.stack(out)


def fetch_many(names, threads=8):
    with ThreadPoolExecutor(threads) as ex:
        return dict(zip(names, ex.map(fetch, names)))


def q8(w):
    s = w.float().abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
    return torch.round(w.float() / s).clamp(-127, 127).to(torch.int8), s.squeeze(-1).to(bf)


# ---------------------------------------------------------------- shared math
def hc(h, hn, hd, hu, hb, dtype):
    g = h.float().reshape(-1, HC, DIM)
    n = ((g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + 1e-6)).reshape(-1, HC * DIM) * (1 + hn.float())).to(dtype)
    m = torch.sigmoid(F.silu((n @ hd.t()) / HC) @ hu.t()).reshape(-1, HC, DIM)
    mixed = (m * n.reshape(-1, HC, DIM)).mean(-2)
    return mixed, (2 * torch.sigmoid((n @ hb.t()) / HC)) if hb is not None else None


def inject(h, y, inj):
    return h + (y.to(bf).unsqueeze(-2) * inj.to(bf).unsqueeze(-1)).flatten(-2)


def rms(x, w, dtype=bf):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + w.float())).to(dtype)


def l2(x):
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)


class Q(torch.nn.Module):
    """holds named weights either as bf16 params or as int8 buffer + bf16 scale"""
    def put(self, name, w, int8):
        if int8:
            q, s = q8(w); self.register_buffer("q_" + name, q); setattr(self, "s_" + name, torch.nn.Parameter(s, requires_grad=False))
        else:
            setattr(self, "w_" + name, torch.nn.Parameter(w.clone(), requires_grad=False))
        self.__dict__.setdefault("_i8", set())
        if int8:
            self._i8.add(name)

    def w(self, name):
        if name in self._i8:
            return self._buffers["q_" + name].to(bf) * getattr(self, "s_" + name)[..., None]
        return getattr(self, "w_" + name)

    def par(self, name, w):
        setattr(self, "p_" + name, torch.nn.Parameter(w.clone(), requires_grad=False))


class LinAttn(Q):
    def __init__(self, W, hcw, int8):
        super().__init__()
        self._i8 = set()
        for k in ("qkv", "z", "o"):
            self.put(k, W[k], int8)
        for k in ("a", "b", "A", "dt", "cw", "nw"):
            self.par(k, W[k])
        for k, v in hcw.items():
            self.par(k, v)
        sel = torch.zeros(NV, NK); sel[torch.arange(NV), torch.arange(NV) // 2] = 1.0
        self.par("sel", sel.to(bf))

    def forward(self, h, cst, S):
        x, inj = hc(h, self.p_hn, self.p_hd, self.p_hu, self.p_hb, bf)
        mq = (x @ self.w("qkv").t()).t()
        xp = torch.cat([cst, mq], 1)
        cw = self.p_cw.squeeze(1)
        conv = F.silu(sum(cw[:, k:k + 1] * xp[:, k:k + 1] for k in range(KS))).t()
        qq, kk, vv = conv.split([NK * KD, NK * KD, NV * VD], -1)
        qq = torch.einsum("vn,tnd->tvd", self.p_sel, qq.reshape(1, NK, KD))[0]
        kk = torch.einsum("vn,tnd->tvd", self.p_sel, kk.reshape(1, NK, KD))[0]
        vv = vv.reshape(NV, VD)
        qq = l2(qq) / KD ** 0.5; kk = l2(kk)
        beta = torch.sigmoid(x @ self.p_b.t())[0]
        g = (-self.p_A.float().exp() * F.softplus(x @ self.p_a.t() + self.p_dt))[0].to(bf)
        S = S * g.exp()[:, None, None]
        kv = torch.bmm(kk[:, None, :], S).squeeze(1)
        S = S + kk[:, :, None] * ((vv - kv) * beta[:, None])[:, None, :]
        o = torch.bmm(qq[:, None, :], S).squeeze(1)
        z = (x @ self.w("z").t()).reshape(NV, VD)
        o = o * torch.rsqrt(o.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(bf) * self.p_nw        # gated RMSNorm, gate = sigmoid (output_gate_type)
        y = (o * torch.sigmoid(z)).reshape(1, NV * VD) @ self.w("o").t()
        return inject(h, y, inj), xp[:, 1:] * 1.0, S


def _rope(x, cos, sin):
    r, rest = x[..., :ROT], x[..., ROT:]
    return torch.cat([r * cos + torch.cat([-r[..., ROT // 2:], r[..., :ROT // 2]], -1) * sin, rest], -1)


class FullAttn(Q):
    def __init__(self, W, hcw, int8):
        super().__init__()
        self._i8 = set()
        for k in ("q", "k", "v", "o"):
            self.put(k, W[k], int8)
        for k in ("qn", "kn"):
            self.par(k, W[k])
        for k, v in hcw.items():
            self.par(k, v)

    def forward(self, h, K, V, onehot, mask, cos, sin):
        x, inj = hc(h, self.p_hn, self.p_hd, self.p_hu, self.p_hb, bf)
        qg = (x @ self.w("q").t()).reshape(NQ, 2 * HD)
        qh, gate = qg[:, :HD], qg[:, HD:]
        qh = _rope(rms(qh, self.p_qn), cos, sin)
        kn = _rope(rms((x @ self.w("k").t()).reshape(NKV, HD), self.p_kn), cos, sin)
        vn = (x @ self.w("v").t()).reshape(NKV, HD)
        if KVW == "index":
            K = K.index_copy(1, onehot, kn[:, None, :]); V = V.index_copy(1, onehot, vn[:, None, :])    # `onehot` is the int64 position here
        else:
            K = K * (1 - onehot) + kn[:, None, :] * onehot
            V = V * (1 - onehot) + vn[:, None, :] * onehot
        sc = torch.einsum("gnd,gld->gnl", qh.reshape(NKV, NQ // NKV, HD), K) * (HD ** -0.5) + mask
        o = torch.einsum("gnl,gld->gnd", torch.softmax(sc.float(), -1).to(bf), V).reshape(1, NQ * HD)
        y = (o * torch.sigmoid(gate.reshape(1, NQ * HD))) @ self.w("o").t()
        return inject(h, y, inj), K * 1.0, V * 1.0


F8 = torch.float8_e4m3fn


KV8_WRITE = os.environ.get("FF_KV8_WRITE", "lead")   # lead: chunks are [tokens, kv head, dim] so the new row broadcasts over leading axes only (the [heads, tokens, dim] layout fails to compile at 32768 tokens)


def kv8_shape(ch):
    return (ch, NKV, HD) if KV8_WRITE == "lead" else (NKV, ch, HD)
KVCH = int(os.environ.get("FF_KVCH", 32768))    # fp8 KV is stored in chunks of KVCH positions: the compiler limits one elementwise kernel to 128 MiB of tensors


def n_kv_chunks():
    return max(1, -(-LMAX // KVCH))


class FullAttn8(FullAttn):
    """FullAttn with an fp8 (e4m3) KV cache in KVCH-position chunks + per-(kv head, token) bf16 scales. NPU facts (bench/qwen4_cast_matrix.py):
    float32->e4m3 and e4m3->float32 casts work, bf16<->e4m3 directly does not, fp8 index_copy does not -> a row is written with torch.where(position mask, row, chunk);
    scales use index_copy. State order: Ks, Vs, K_0..K_{n-1}, V_0..V_{n-1}."""
    def forward(self, h, Ks, Vs, idx, wm, mask, cos, sin, *kv):
        n = len(kv) // 2; ch = LMAX // n
        x, inj = hc(h, self.p_hn, self.p_hd, self.p_hu, self.p_hb, bf)
        qg = (x @ self.w("q").t()).reshape(NQ, 2 * HD)
        qh, gate = qg[:, :HD], qg[:, HD:]
        qh = _rope(rms(qh, self.p_qn), cos, sin)
        kn = _rope(rms((x @ self.w("k").t()).reshape(NKV, HD), self.p_kn), cos, sin)
        vn = (x @ self.w("v").t()).reshape(NKV, HD)

        def q8(r):
            s = (r.float().abs().amax(-1, keepdim=True) / 448).clamp_min(1e-8).to(bf)     # the bf16 scale that is stored is also the one used to quantize
            sf = (s @ torch.ones(1, HD, dtype=bf)).float()    # [NKV, HD] via a K=1 matmul: a [NKV] scale input inside the fused select is mis-aligned by the compiler
            return (r.float() / sf).to(F8), s
        kq, ksn = q8(kn); vq, vsn = q8(vn)
        Ks = Ks.index_copy(1, idx, ksn[:, None, :]); Vs = Vs.index_copy(1, idx, vsn[:, None, :])
        Ks_, Vs_ = Ks[..., 0][:, None, :], Vs[..., 0][:, None, :]
        qg_ = qh.reshape(NKV, NQ // NKV, HD)
        if KV8_WRITE == "lead":
            wl = [wm[0, c * ch:(c + 1) * ch][:, :, None] for c in range(n)]      # [ch, 1, 1]
            K = [torch.where(wl[c], kq[None], kv[c]) for c in range(n)]
            V = [torch.where(wl[c], vq[None], kv[n + c]) for c in range(n)]
        elif KV8_WRITE == "f32where":    # same values, the select runs in float32 and is cast back (avoids a fused fp8 select the compiler rejects in a larger graph)
            K = [torch.where(wm[:, c * ch:(c + 1) * ch], kq.float()[:, None, :], kv[c].float()).to(F8) for c in range(n)]
            V = [torch.where(wm[:, c * ch:(c + 1) * ch], vq.float()[:, None, :], kv[n + c].float()).to(F8) for c in range(n)]
        elif KV8_WRITE == "expand":    # materialize the row at chunk size first: the select then needs no mid-axis broadcast
            wmx = [wm[:, c * ch:(c + 1) * ch].expand(NKV, ch, HD) for c in range(n)]
            K = [torch.where(wmx[c], kq[:, None, :].expand(NKV, ch, HD).contiguous(), kv[c]) for c in range(n)]
            V = [torch.where(wmx[c], vq[:, None, :].expand(NKV, ch, HD).contiguous(), kv[n + c]) for c in range(n)]
        else:
            K = [torch.where(wm[:, c * ch:(c + 1) * ch], kq[:, None, :], kv[c]) for c in range(n)]
            V = [torch.where(wm[:, c * ch:(c + 1) * ch], vq[:, None, :], kv[n + c]) for c in range(n)]
        ein1, ein2 = ("gnd,lgd->gnl", "gnl,lgd->gnd") if KV8_WRITE == "lead" else ("gnd,gld->gnl", "gnl,gld->gnd")
        sc = torch.cat([torch.einsum(ein1, qg_, K[c].float().to(bf)) for c in range(n)], -1) * Ks_ * (HD ** -0.5) + mask
        pr = torch.softmax(sc.float(), -1).to(bf) * Vs_
        o = sum(torch.einsum(ein2, pr[..., c * ch:(c + 1) * ch], V[c].float().to(bf)) for c in range(n)).reshape(1, NQ * HD)
        y = (o * torch.sigmoid(gate.reshape(1, NQ * HD))) @ self.w("o").t()
        return (inject(h, y, inj), Ks, Vs) + tuple(K) + tuple(V)


class FA8Pre(FullAttn):
    """fp8-KV attention, program 1/3 (per layer): projections, rope, per-token quantization. Chunk programs and the combine step follow (one fused graph over >=4 chunks hits the compiler's memory explosion)."""
    def __init__(self, W, hcw, int8):
        Q.__init__(self); self._i8 = set()
        for k in ("q", "k", "v"):
            self.put(k, W[k], int8)
        for k in ("qn", "kn"):
            self.par(k, W[k])
        for k, v in hcw.items():
            self.par(k, v)

    def forward(self, h, cos, sin):
        x, _ = hc(h, self.p_hn, self.p_hd, self.p_hu, self.p_hb, bf)
        qg = (x @ self.w("q").t()).reshape(NQ, 2 * HD)
        qh, gate = qg[:, :HD], qg[:, HD:]
        qh = _rope(rms(qh, self.p_qn), cos, sin)
        kn = _rope(rms((x @ self.w("k").t()).reshape(NKV, HD), self.p_kn), cos, sin)
        vn = (x @ self.w("v").t()).reshape(NKV, HD)
        kq, ksn = _q8row(kn); vq, vsn = _q8row(vn)
        return qh.reshape(NKV, NQ // NKV, HD), gate.reshape(1, NQ * HD), kq, vq, ksn, vsn


def _q8row(r):
    s = (r.float().abs().amax(-1, keepdim=True) / 448).clamp_min(1e-8).to(bf)     # the bf16 scale that is stored is also the one used to quantize
    sf = (s @ torch.ones(1, HD, dtype=bf)).float()    # [NKV, HD] via a K=1 matmul: a [NKV] scale input inside the fused select is mis-aligned by the compiler
    return (r.float() / sf).to(F8), s


class FA8Chunk(Q):
    """program 2/3: one KVCH-token chunk (no weights, one compiled program shared by every chunk and layer): write the new row where the position mask is set,
    then partial attention (running max m, sum l, unnormalised o) over the chunk. Chunks are [tokens, kv head, dim]."""
    def __init__(self, W=None):
        super().__init__()
        self._i8 = set()
        self.par("dummy", torch.zeros(1, dtype=bf))

    def forward(self, qh, kq, vq, ksn, vsn, wl, mask, Kc, Vc, Ksc, Vsc):
        Kc = torch.where(wl, kq[None], Kc); Vc = torch.where(wl, vq[None], Vc)
        Ksc = torch.where(wl, ksn[None], Ksc); Vsc = torch.where(wl, vsn[None], Vsc)
        ks = Ksc[..., 0].t()[:, None, :]; vs = Vsc[..., 0].t()[:, None, :]
        sc = (torch.einsum("gnd,lgd->gnl", qh, Kc.float().to(bf)) * ks * (HD ** -0.5) + mask).float()
        m = sc.amax(-1, keepdim=True)
        pe = torch.exp(sc - m)
        o = torch.einsum("gnl,lgd->gnd", (pe.to(bf) * vs), Vc.float().to(bf))
        return m, pe.sum(-1, keepdim=True), o.float(), Kc, Vc, Ksc, Vsc


class FA8Post(FullAttn):
    """program 3/3: merge the chunks' partial softmaxes, output projection, residual injection"""
    def __init__(self, W, hcw, int8):
        Q.__init__(self); self._i8 = set()
        self.put("o", W["o"], int8)
        for k, v in hcw.items():
            self.par(k, v)

    def forward(self, h, gate, *parts):
        n = len(parts) // 3
        ms, ls, os_ = parts[:n], parts[n:2 * n], parts[2 * n:]
        _, inj = hc(h, self.p_hn, self.p_hd, self.p_hu, self.p_hb, bf)
        M = ms[0]
        for m in ms[1:]:
            M = torch.maximum(M, m)
        ws = [torch.exp(m - M) for m in ms]
        den = sum(w * l for w, l in zip(ws, ls))
        o = (sum(w * x for w, x in zip(ws, os_)) / den).to(bf).reshape(1, NQ * HD)
        y = (o * torch.sigmoid(gate)) @ self.w("o").t()
        return inject(h, y, inj)


IDX_H, IDX_D, IDX_RATIO, IDX_BUDGET = 4, 128, 4, 2048
TOPK_MAX = 32768


def qsa():
    """QSA selection only changes attention once more than IDX_BUDGET + ratio - 1 tokens are visible; a longer KV length needs the indexer in the graph"""
    return LMAX > IDX_BUDGET


class QSAIndex(Q):
    """QSA indexer as its own program (HF Qwen4ExpTextQSAIndexer): 4-token blocks are scored with the mean of their index keys, the best IDX_BUDGET/4
    complete blocks plus the incomplete tail stay visible. Returns the attention mask with the unselected tokens added as -1e4 and the updated index-key cache.
    Ties at the threshold keep every tied block (HF topk picks one arbitrarily). Separate from FullAttn: one fused graph hit the compiler's memory explosion."""
    def __init__(self, W, hcw, int8):
        super().__init__()
        self._i8 = set()
        for k in ("iqk", "iqn", "ikn"):
            self.par(k, W[k])
        for k, v in hcw.items():
            self.par(k, v)

    def forward(self, h, IK, onehot, mask, cos, sin, bcos, bsin):
        x, _ = hc(h, self.p_hn, self.p_hd, self.p_hu, self.p_hb, bf)
        nb = LMAX // IDX_RATIO
        iqk = x @ self.p_iqk.t()
        iq = _rope(rms(iqk[:, :IDX_H * IDX_D].reshape(IDX_H, IDX_D), self.p_iqn), cos, sin)
        IK = IK.index_copy(0, onehot, iqk[:, IDX_H * IDX_D:]) if KVW in ("index", "fp8") else IK * (1 - onehot) + iqk[:, IDX_H * IDX_D:] * onehot
        kb = _rope(rms(IK.float().reshape(nb, IDX_RATIO, IDX_D).mean(1).to(bf), self.p_ikn), bcos, bsin)
        sc = torch.relu(iq.float() @ kb.float().t()).sum(0) / math.sqrt(IDX_D)
        bvalid = mask.reshape(nb, IDX_RATIO)[:, IDX_RATIO - 1] == 0           # block complete = its last token is visible
        sc = torch.where(bvalid, sc, torch.full_like(sc, -1e30))
        k = IDX_BUDGET // IDX_RATIO
        if nb > TOPK_MAX:       # the compiler lowers topk only up to TOPK_MAX elements: top-k of the per-group top-k's is the same k-th value
            sc_t = sc.reshape(nb // TOPK_MAX, TOPK_MAX).topk(k, dim=-1).values.reshape(-1)
        else:
            sc_t = sc
        thr = sc_t.topk(k).values[-1]
        bv = bvalid[:, None].expand(nb, IDX_RATIO).reshape(1, LMAX)
        keep = ((sc >= thr) & bvalid)[:, None].expand(nb, IDX_RATIO).reshape(1, LMAX) | ((mask == 0) & ~bv)
        mo = mask + (~keep).to(bf) * (-1e4)
        if KVW == "fp8":
            ch = LMAX // n_kv_chunks()
            return tuple(mo[:, c * ch:(c + 1) * ch] * 1.0 for c in range(n_kv_chunks())) + (IK * 1.0,)
        return mo, IK * 1.0


QSA_KB = os.environ.get("FF_QSA_KB", "1") != "0"     # cache the rms+rope'd block keys: a token recomputes one block, not every block


def hist_threshold(sc, k, nbins=256, piece=65536):
    """count scores >= each of `nbins` edges (a [blocks, nbins] comparison summed over blocks, in pieces of `piece` blocks), pick the last edge that still keeps k,
    then split that bin again; invalid blocks hold -1e30 and never count. Fewer than k valid blocks give the lowest edge (0): every valid block is kept."""
    ar = torch.arange(nbins, dtype=torch.float32)
    def count(edges):
        return sum((sc[i:i + piece, None] >= edges[None, :]).float().sum(0) for i in range(0, sc.shape[0], piece))
    def pick(edges, cnt):
        j = ((cnt >= k).float().sum() - 1).clamp(min=0)
        return ((ar == j).float() * edges).sum()
    hi = sc.amax().clamp(min=1e-12)
    e1 = hi * ar / nbins
    lo2 = pick(e1, count(e1))
    e2 = lo2 + (hi / nbins) * ar / nbins
    return pick(e2, count(e2))


QSA_THR = os.environ.get("FF_QSA_THR", "topk")   # how the k-th best block score is found: topk (two-stage, TOPK_MAX groups) | gN (N groups) | bisN (N value-bisection steps)


def qsa_threshold(sc, nb, k):
    """k-th largest block score. topk is the slow part of the QSA program (~2.7 of 3.2 ms/call at 262144, measured by qwen4_qsa_bench.py)"""
    if QSA_THR.startswith("g"):
        G = int(QSA_THR[1:])
        return sc.reshape(G, nb // G).topk(k, dim=-1).values.reshape(-1).topk(k).values[-1]
    if QSA_THR == "hist":      # two counting passes of 256 value bins each (no topk): a threshold within max/65536 of the k-th score, keeping at most a block or two extra
        return hist_threshold(sc, k)
    if QSA_THR.startswith("bis"):
        lo, hi = torch.zeros(()), sc.amax()
        for _ in range(int(QSA_THR[3:])):
            mid = (lo + hi) * 0.5
            ok = ((sc >= mid).float().sum() >= k).float()
            lo = lo + (mid - lo) * ok; hi = hi + (mid - hi) * (1 - ok)
        return lo
    sc_t = sc.reshape(nb // TOPK_MAX, TOPK_MAX).topk(k, dim=-1).values.reshape(-1) if nb > TOPK_MAX else sc
    return sc_t.topk(k).values[-1]


class QSAIndexKB(QSAIndex):
    """QSAIndex with a block-key cache KB [nb, 128]: the keys of a 4-token block change only while its tokens arrive, so each call recomputes the current block's row"""
    def _row(self, IK, idx4, bc, bs):
        return _rope(rms(IK[idx4].float().mean(0, keepdim=True).to(bf), self.p_ikn), bc, bs)

    def forward(self, h, IK, KB, onehot, idx4, bidx, mask, cos, sin, bc, bs):
        x, _ = hc(h, self.p_hn, self.p_hd, self.p_hu, self.p_hb, bf)
        nb = LMAX // IDX_RATIO
        iqk = x @ self.p_iqk.t()
        iq = _rope(rms(iqk[:, :IDX_H * IDX_D].reshape(IDX_H, IDX_D), self.p_iqn), cos, sin)
        IK = IK.index_copy(0, onehot, iqk[:, IDX_H * IDX_D:])
        KB = KB.index_copy(0, bidx, self._row(IK, idx4, bc, bs))
        sc = torch.relu(iq.float() @ KB.float().t()).sum(0) / math.sqrt(IDX_D)
        bvalid = mask.reshape(nb, IDX_RATIO)[:, IDX_RATIO - 1] == 0
        sc = torch.where(bvalid, sc, torch.full_like(sc, -1e30))
        k = IDX_BUDGET // IDX_RATIO
        thr = qsa_threshold(sc, nb, k)
        bv = bvalid[:, None].expand(nb, IDX_RATIO).reshape(1, LMAX)
        keep = ((sc >= thr) & bvalid)[:, None].expand(nb, IDX_RATIO).reshape(1, LMAX) | ((mask == 0) & ~bv)
        mo = mask + (~keep).to(bf) * (-1e4)
        ch = LMAX // n_kv_chunks()
        return tuple(mo[:, c * ch:(c + 1) * ch] * 1.0 for c in range(n_kv_chunks())) + (IK * 1.0, KB * 1.0)


class QSAWriteKB(QSAIndexKB):
    """index-key + block-key write only (the scoring is skipped while the visible tokens fit the budget)"""
    def forward(self, h, IK, KB, onehot, idx4, bidx, bc, bs):
        x, _ = hc(h, self.p_hn, self.p_hd, self.p_hu, self.p_hb, bf)
        IK = IK.index_copy(0, onehot, (x @ self.p_iqk.t())[:, IDX_H * IDX_D:])
        return IK * 1.0, KB.index_copy(0, bidx, self._row(IK, idx4, bc, bs)) * 1.0


QSA_SEG = os.environ.get("FF_QSA_SEG", "0") == "1"   # QSA as small programs per KV chunk (prep, score x chunk, threshold, mask x chunk) instead of one program over every block: compile memory/time
_NEGK = {}


class QSAPrep(QSAIndex):
    """segmented QSA 1/4: index query + this token's index key into the 4-row block buffer IKB (the host passes zeros when a new block starts), block key row into
    the current chunk's block-key cache KBc. Returns (iq, IKB, KBc)."""
    def forward(self, h, IKB, KBc, ohr, bidx, cos, sin, bc, bs):
        x, _ = hc(h, self.p_hn, self.p_hd, self.p_hu, self.p_hb, bf)
        iqk = x @ self.p_iqk.t()
        iq = _rope(rms(iqk[:, :IDX_H * IDX_D].reshape(IDX_H, IDX_D), self.p_iqn), cos, sin)
        IKB = IKB.index_copy(0, ohr, iqk[:, IDX_H * IDX_D:])
        row = _rope(rms(IKB.float().mean(0, keepdim=True).to(bf), self.p_ikn), bc, bs)
        return iq * 1.0, IKB * 1.0, KBc.index_copy(0, bidx, row) * 1.0


def seg_chunks(nc, ch):
    """KV chunks per QSA score segment: as many as keep one topk within TOPK_MAX blocks (a topk call has a large fixed cost, so fewer and bigger is faster)"""
    s = max(1, min(nc, TOPK_MAX // (ch // IDX_RATIO)))
    assert nc % s == 0, (nc, s)
    return s


class QSAScore(Q):
    """segmented QSA 2/4 (no weights, shared by every segment and layer): block scores of one segment of chunks (-1e30 where the block is incomplete), their top-k
    values and the k-th of them. Inputs: iq, the segment's block-key chunks, then its mask chunks."""
    def __init__(self, W=None):
        super().__init__()
        self._i8 = set()
        self.par("dummy", torch.zeros(1, dtype=bf))

    def forward(self, iq, *kv):
        n = len(kv) // 2
        KB, maskc = torch.cat(kv[:n]), torch.cat(kv[n:], 1)
        sb = KB.shape[0]
        sc = torch.relu(iq.float() @ KB.float().t()).sum(0) / math.sqrt(IDX_D)
        bvalid = maskc.reshape(sb, IDX_RATIO)[:, IDX_RATIO - 1] == 0
        sc = torch.where(bvalid, sc, torch.full_like(sc, -1e30))
        v = sc.topk(IDX_BUDGET // IDX_RATIO).values
        return sc * 1.0, v * 1.0, v[-1:] * 1.0


class QSAThr(Q):
    """segmented QSA 3/4 (only with 2+ active segments): k-th largest block score from the segments' top-k values (top-k of the per-segment top-k's is the global k-th value)"""
    def __init__(self, W=None):
        super().__init__()
        self._i8 = set()
        self.par("dummy", torch.zeros(1, dtype=bf))

    def forward(self, *tops):
        return torch.cat(tops).topk(IDX_BUDGET // IDX_RATIO).values[-1:] * 1.0


def thr_class(n):
    return type(f"QSAThr{n}", (QSAThr,), {})


class QSAMask(Q):
    """segmented QSA 4/4: a segment's chunk masks with the unselected tokens added as -1e4 (same rule as QSAIndex). Inputs: sc, thr, the segment's mask chunks."""
    def __init__(self, W=None):
        super().__init__()
        self._i8 = set()
        self.par("dummy", torch.zeros(1, dtype=bf))

    def forward(self, sc, thr, *masks):
        n = len(masks); m = torch.cat(masks, 1)
        sb, ch = sc.shape[0], m.shape[1]
        bvalid = m.reshape(sb, IDX_RATIO)[:, IDX_RATIO - 1] == 0
        bv = bvalid[:, None].expand(sb, IDX_RATIO).reshape(1, ch)
        keep = ((sc >= thr) & bvalid)[:, None].expand(sb, IDX_RATIO).reshape(1, ch) | ((m == 0) & ~bv)
        mo = (m + (~keep).to(bf) * (-1e4)) * 1.0
        w = ch // n
        return tuple(mo[:, j * w:(j + 1) * w] * 1.0 for j in range(n))


def thr_sizes(nseg):
    """segment counts the threshold program is compiled for: 2, 4, 8, ... up to nseg (an active count between is padded up)"""
    out, n = [], 2
    while n < nseg:
        out.append(n); n *= 2
    return out + [nseg] if nseg > 1 else []


QSA_CPU = os.environ.get("QWEN4_QSA_CPU", "1") == "1"   # block scores, k-th value and masks on the host (the NPU score program scans a whole 32768-token segment every token)
QM = {}   # the running request's host copy of the block keys: layer index -> dict(kb=float32 [LMAX/4, 128], n=rows that are final); the daemon swaps it with the request


_HOLD = []


def _read(ts, during=None):
    """device tensors to the host with one wait (each blocking .cpu() costs ~0.1 ms of fixed latency). `during` queues more NPU work after the copies and
    before the wait: the host waits for the copies' event, not for that work, so it overlaps the host computation that follows."""
    out = [t.to("cpu", non_blocking=True) for t in ts]
    st = ft.current_stream(DEV)
    ev = st.record_event() if during else None
    if during:
        during()
    (ev.synchronize if ev is not None else st.synchronize)()
    return out


_MBUF = {}


def _build_mask(keep, nb, pos, span):
    """bf16 [span] mask: 0 for the tokens of kept blocks and of the unfinished block, -1e4 elsewhere. One host buffer, reused: the previous layer's copy of it has
    finished by the time the next layer's read returned."""
    if "buf" not in _MBUF:
        _MBUF["buf"] = np.zeros(LMAX, np.int16)
        _MBUF["neg"] = int(torch.tensor([-1e4], dtype=bf).view(torch.int16)[0])
    v = _MBUF["buf"][:span]
    v.fill(_MBUF["neg"])
    v[:nb * IDX_RATIO] = np.where(np.repeat(keep, IDX_RATIO), 0, _MBUF["neg"])
    v[nb * IDX_RATIO:pos + 1] = 0
    return torch.from_numpy(v).view(bf)


def _ikn_pick(L, ikb, kbh, dev_row):
    """which of the layer's 128-long bf16 weights is the block-key norm: the one whose host row matches the device row (None: leave this layer on the NPU score)"""
    best = None
    for cand in L["ikn_c"]:
        row = _rope(rms(ikb.float().mean(0, keepdim=True).to(bf), cand.cpu()), kbh[2], kbh[3]).float()
        err = float((row - dev_row.float()).abs().max() / (dev_row.float().abs().max() + 1e-6))
        if err < 0.03 and (best is None or err < best[0]):
            best = (err, cand.cpu())
    return best[1] if best else False


def qsa_cpu(L, li, iq, ikb, kbh, pos, ch, active, mk_chunks, ik, cj, thunk=None, side=None):
    """QSA scoring on the host: same rule as QSAScore/QSAThr/QSAMask (ties at the k-th score kept, the unfinished block stays visible) over the complete blocks only.
    Returns the masks of the active chunks, or None when this layer cannot use it."""
    if L.get("ikn") is False or not L.get("ikn_c"):
        return None
    b, sb, k = pos // IDX_RATIO, ch // IDX_RATIO, IDX_BUDGET // IDX_RATIO
    nb = (pos + 1) // IDX_RATIO                              # complete blocks
    if nb < k:
        return None
    row = pos % IDX_RATIO == IDX_RATIO - 1 or L.get("ikn") is None     # only a finished block enters the scores: its row is needed then (and to pick the norm weight)
    got = _read([iq, ikb] if row else [iq], (lambda: side.append(thunk())) if thunk is not None else None)
    iq_h, ikb_h = got[0], got[-1]
    if L.get("ikn") is None:
        L["ikn"] = _ikn_pick(L, ikb_h, kbh, L["st"][ik + 1 + cj].cpu()[b - cj * sb:b - cj * sb + 1])
        if L["ikn"] is False:
            return None
    m = QM.setdefault(li, dict(kb=torch.zeros(LMAX // IDX_RATIO, IDX_D), n=0))
    if m["n"] < b:       # first QSA token of this request, after a swap or prefix hit, or after chunked prefill: the final rows come from the device
        for q in range(m["n"] // sb, (b - 1) // sb + 1):
            lo, hi = max(m["n"], q * sb), min(b, (q + 1) * sb)
            m["kb"][lo:hi] = L["st"][ik + 1 + q].cpu()[lo - q * sb:hi - q * sb].float()
        m["n"] = b
    if pos % IDX_RATIO == IDX_RATIO - 1:
        m["kb"][b] = _rope(rms(ikb_h.float().mean(0, keepdim=True).to(bf), L["ikn"]), kbh[2], kbh[3]).float()[0]
    sc = torch.relu(iq_h.float() @ m["kb"][:nb].t()).sum(0) / math.sqrt(IDX_D)
    scn = sc.numpy()
    thr = np.partition(scn, nb - k)[nb - k]
    mk = _build_mask(scn >= thr, nb, pos, active * ch)
    if pos % IDX_RATIO == IDX_RATIO - 1:
        m["n"] = b + 1
    _HOLD[:] = [mk]            # the copy is queued, not finished: the host buffer must stay until the next layer's call
    return [mk[j * ch:(j + 1) * ch][None].to(DEV, non_blocking=True) for j in range(active)] + list(mk_chunks[active:])


def qsa_seg_run(progs, L, h, pos, nc, ch, active, mk_chunks, c, s, sgi, kbi, dense, li=0, kbh=None, thunk=None, side=None):
    """one layer's segmented QSA: updates the layer state, returns the per-chunk masks"""
    prep, score, thrs, maskp = progs
    ik = ik_index()
    cj = pos // ch
    k = IDX_BUDGET // IDX_RATIO
    if "z" not in _NEGK:
        _NEGK["z"] = torch.full((k,), -1e30).to(DEV)      # built on the host: arithmetic on the device would compile a kernel at run time
        _NEGK["ikb"] = torch.zeros(IDX_RATIO, IDX_D, dtype=bf).to(DEV)
    ikb = _NEGK["ikb"] if pos % IDX_RATIO == 0 else L["st"][ik]
    iq, L["st"][ik], L["st"][ik + 1 + cj] = prep(h, ikb, L["st"][ik + 1 + cj], sgi[0], sgi[1], c, s, kbi[2], kbi[3])
    if dense:
        return mk_chunks
    if QSA_CPU and kbh is not None:
        out = qsa_cpu(L, li, iq, L["st"][ik], kbh, pos, ch, active, mk_chunks, ik, cj, thunk, side)
        if out is not None:
            return out
        mkh = rope_inputs(pos)[1]                            # the NPU score reads every chunk's mask
        mk_chunks = [t if t is not None else mkh[:, j * ch:(j + 1) * ch].to(DEV) for j, t in enumerate(mk_chunks)]
    segc = seg_chunks(nc, ch)
    aseg = (active - 1) // segc + 1
    un = lambda o: o[0] if isinstance(o, (list, tuple)) else o
    res = []
    for j in range(aseg):
        r = range(j * segc, (j + 1) * segc)
        res.append(score(iq, *[L["st"][ik + 1 + q] for q in r], *[mk_chunks[q] for q in r]))
    if aseg == 1:
        thr = res[0][2]
    else:
        n = min(x for x in thrs if x >= aseg)
        thr = un(thrs[n](*([r_[1] for r_ in res] + [_NEGK["z"]] * (n - aseg))))
    out = list(mk_chunks)
    for j in range(aseg):
        ms = maskp(res[j][0], thr, *mk_chunks[j * segc:(j + 1) * segc])
        out[j * segc:(j + 1) * segc] = list(ms) if isinstance(ms, (list, tuple)) else [ms]
    return out


def kb_inputs(pos):
    """host inputs of the block-key cache for position `pos`: the block's 4 token rows, its row, and its rope angle (first position of the block)"""
    b = pos // IDX_RATIO
    f = (b * IDX_RATIO) * (1.0 / (1e7 ** (torch.arange(0, ROT, 2).float() / ROT)))
    e = torch.cat([f, f])
    return (torch.arange(b * IDX_RATIO, (b + 1) * IDX_RATIO), torch.tensor([b]), e.cos()[None].to(bf), e.sin()[None].to(bf))


class Moe(Q):
    def __init__(self, W, hcw, int8):
        super().__init__()
        self._i8 = set()
        self.put("gu", W["gu"], int8); self.put("dn", W["dn"], int8)
        for k in ("gate", "sg", "su", "sd", "seg"):
            self.par(k, W[k])
        for k, v in hcw.items():
            self.par(k, v)

    def forward(self, h):
        x, inj = hc(h, self.p_hn, self.p_hd, self.p_hu, self.p_hb, bf)
        probs = F.softmax((x @ self.p_gate.t()).float(), dim=-1)
        v, i = probs.topk(TOPK, -1)
        dense = torch.zeros_like(probs).scatter(1, i, v / v.sum(-1, keepdim=True)).to(bf)
        g, u = torch.einsum("th,efh->etf", x, self.w("gu")).chunk(2, -1)
        o = torch.einsum("eti,ehi->eth", F.silu(g) * u, self.w("dn"))
        y = torch.einsum("te,eth->th", dense, o)
        s = (F.silu(x @ self.p_sg.t()) * (x @ self.p_su.t())) @ self.p_sd.t()
        y = y + torch.sigmoid(x @ self.p_seg.t()) * s
        return inject(h, y, inj)


class MoeSparse(Moe):
    """same math as Moe, but only the TOPK selected experts are read from the stored tables (in-graph top-k + row gather)."""
    def forward(self, h):
        x, inj = hc(h, self.p_hn, self.p_hd, self.p_hu, self.p_hb, bf)
        probs = F.softmax((x @ self.p_gate.t()).float(), dim=-1)
        v, i = probs.topk(TOPK, -1)
        idx = i[0]
        wv = (v / v.sum(-1, keepdim=True)).to(bf)                                   # [1,K]
        def sel(name):
            if name in self._i8:
                return self._buffers["q_" + name][idx].to(bf) * getattr(self, "s_" + name)[idx][..., None]
            return getattr(self, "w_" + name)[idx]
        g, u = torch.einsum("th,efh->etf", x, sel("gu")).chunk(2, -1)
        o = torch.einsum("eti,ehi->eth", F.silu(g) * u, sel("dn"))                  # [K,1,H]
        y = torch.einsum("te,eth->th", wv, o)
        s = (F.silu(x @ self.p_sg.t()) * (x @ self.p_su.t())) @ self.p_sd.t()
        y = y + torch.sigmoid(x @ self.p_seg.t()) * s
        return inject(h, y, inj)


class QSAWrite(Q):
    """index-key write only: the QSA scoring (the expensive part) is skipped while the visible tokens fit the budget, but every token's index key must still be stored"""
    def __init__(self, W, hcw, int8):
        super().__init__()
        self._i8 = set()
        self.par("iqk", W["iqk"])
        for k, v in hcw.items():
            self.par(k, v)

    def forward(self, h, IK, onehot):
        x, _ = hc(h, self.p_hn, self.p_hd, self.p_hu, self.p_hb, bf)
        return IK.index_copy(0, onehot, (x @ self.p_iqk.t())[:, IDX_H * IDX_D:]) * 1.0


class LinFused(Q):
    """linear attention + MoE of one layer as one program (one call fewer per layer; per-call dispatch is the decode floor)"""
    def __init__(self, W, hcw, int8):
        super().__init__()
        self._i8 = set()
        self.a = LinAttn(W[0], hcw[0], int8[0]); self.m = MoeSparse(W[1], hcw[1], int8[1])

    def forward(self, h, cst, S):
        h, c2, S2 = self.a(h, cst, S)
        return self.m(h), c2, S2


class FA8PostMoe(Q):
    """FA8Post + MoE of one full-attention layer as one program"""
    def __init__(self, W, hcw, int8):
        super().__init__()
        self._i8 = set()
        self.a = FA8Post(W[0], hcw[0], int8[0]); self.m = MoeSparse(W[1], hcw[1], int8[1])

    def forward(self, h, gate, *parts):
        return self.m(self.a(h, gate, *parts))


class Head(Q):
    def __init__(self, W):
        super().__init__()
        self._i8 = set()
        self.put("lm", W["lm"], HEAD8)
        for k in ("hn", "hd", "hu"):
            self.par(k, W[k])

    def forward(self, h):
        x, _ = hc(h, self.p_hn, self.p_hd, self.p_hu, None, bf)
        return x @ self.w("lm").t()


# ---------------------------------------------------------------- program cache: one compiled program per (class, int8)
import furiosa.torch as ft

DEV = torch.device("furiosa:0")
STACK = ExitStack()
PROGS = {}


FUSE = os.environ.get("FF_FUSE", "1") != "0"      # fuse the MoE into the attention program of its layer (fewer program calls)
SPARSE = os.environ.get("FF_SPARSE", "1") != "0"   # 1: only the 8 routed experts are read per token (in-graph top-k + gather)
HOOK = None   # pack builder: HOOK(key, parts, slots) is called for every layer's program (see qwen4_pack.py)
CUR = None    # (layer index, "a" | "m" | "head") while building


def make(cls, W, hcw, int8, example):
    """-> (callable taking user inputs, resident device args). Compiles once per (cls,int8); later layers reuse the program."""
    m = (cls(W, hcw, int8) if hcw is not None else cls(W)).eval()
    key = (cls.__name__, int8)
    try:    # compile-time only (FuryNo5; formerly tplmachine)
        from furyno5.direct_runtime import prepare_model
    except ImportError:
        from tplmachine.direct_runtime import prepare_model
    os.makedirs(ART, exist_ok=True)
    dm = prepare_model(m, example, artifact_root=tempfile.mkdtemp(dir=ART))
    dm = dm.__enter__()
    parts = dm.export_parts()
    args = [v.to(DEV) for v in parts["runtime_args"]]
    slots = [i for i, s in enumerate(parts["bindings"]["inputs"]) if s["kind"] == "user_input"]
    if HOOK:
        HOOK(key, parts, slots)
    if key not in PROGS:
        STACK.callback(dm.__exit__, None, None, None)
        PROGS[key] = (ft.Runnable(ft.ir.Runnable.deserialize(parts["runnable"])).to(DEV), slots, [tuple(v.shape) for v in args])
        LOG("compiled", key, "user slots", slots)
    else:
        assert [tuple(v.shape) for v in args] == PROGS[key][2], "argument layout differs between layers"
        dm.__exit__(None, None, None)
    prog, slots, _ = PROGS[key]

    def run(*ins):
        a = list(args)
        for j, i in enumerate(slots):
            a[i] = ins[j]
        return prog(*a)
    return run, sum(v.numel() * v.element_size() for v in args)


# ---------------------------------------------------------------- host side: n-gram ids + PLE (layer 1)
def _is_prime(v):
    return v >= 2 and all(v % d for d in range(2, math.isqrt(v) + 1))


def head_vocab(ple_index=0, heads=16, base=10_000_000):
    out, p = [], base - 1
    for gi in range(ple_index * heads, ple_index * heads + heads):
        p = base - 1
        for _ in range(gi + 1):
            p += 1
            while not _is_prime(p):
                p += 1
        out.append(p)
    return out


M64 = (1 << 64) - 1
def _splitmix(v):
    v = (v + 0x9E3779B97F4A7C15) & M64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & M64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & M64
    return (v ^ (v >> 31)) & M64


def multipliers(vocab=248320, ngram=3, ple_index=0, seed=1234):
    half = max(1, ((1 << 63) - 1) // vocab // 2)
    base = seed + 10007 * ple_index
    return [2 * (_splitmix((base + 0x9E3779B97F4A7C15 * (i + 1)) & M64) % half) + 1 for i in range(ngram)]


MULT = torch.tensor(multipliers(), dtype=torch.long)
HV = head_vocab()
HV_T = torch.tensor(HV, dtype=torch.long)
HOFF = torch.tensor([sum(HV[:i]) for i in range(16)], dtype=torch.long)


def ngram_rows(tokens):
    """row indices (16) into the concatenated n-gram table for the LAST token of `tokens` (eos-padded history)."""
    hist = [EOS, EOS] + list(tokens)
    p = len(hist) - 1
    last_eos = max([i for i, t in enumerate(hist[:p]) if t == EOS], default=-1)
    seg_start = last_eos + 1
    sh = []
    for s in range(3):
        src = p - s
        valid = (p - seg_start >= s) and src >= 0
        sh.append(hist[src] if (s == 0 or valid) else EOS)
    ids = []
    for ng in range(2, 4):
        mixed = sh[0] * MULT[0]
        for k in range(1, ng):
            mixed = torch.bitwise_xor(mixed, sh[k] * MULT[k])
        a = (ng - 2) * 8
        ids.append(torch.remainder(mixed, HV_T[a:a + 8]) + HOFF[a:a + 8])
    return torch.cat(ids).tolist()


SHARD_ROWS = 1250028
NGRAM_SHARDS = 128
NGRAM_ROW_BYTES = DIM // 16 * 2        # 128 bf16 values
_row_cache = {}
ROW_CACHE_MAX = int(os.environ.get("QWEN4_ROW_CACHE_ROWS", 65536))   # rows kept between calls (about 60 MB)


def ngram_name(i):
    return f"{LM}layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"


_FDS = {}
NGRAM_LOCAL = {}   # table part -> (local file, byte offset of its first row); filled by the packaged runtime from the original checkpoint


def ngram_row(r):
    """one table row: from the original checkpoint on disk, else (while building on the producer) from the source cache / repo"""
    part, row = r // SHARD_ROWS, r % SHARD_ROWS
    if part in NGRAM_LOCAL:
        path, start = NGRAM_LOCAL[part]
        fd = _FDS.get(path)              # one open per original file: a chunk reads hundreds of rows
        if fd is None:
            fd = _FDS.setdefault(path, os.open(path, os.O_RDONLY))
        return torch.frombuffer(bytearray(os.pread(fd, NGRAM_ROW_BYTES, start + row * NGRAM_ROW_BYTES)), dtype=bf)
    return fetch(ngram_name(part), [row])[0]


def ngram_embed(tokens):
    rows = ngram_rows(tokens)
    need = [r for r in rows if r not in _row_cache]
    with ThreadPoolExecutor(16) as ex:
        for r, v in zip(need, ex.map(ngram_row, need)):
            _row_cache[r] = v
    out = torch.cat([_row_cache[r] for r in rows]).float()[None]               # [1,2048]
    while len(_row_cache) > ROW_CACHE_MAX:      # oldest first; unbounded, the cache grew ~0.9 KB per distinct row read and was never freed
        del _row_cache[next(iter(_row_cache))]
    return out


PLE_BF16 = os.environ.get("QWEN4_PLE_BF16", "1") == "1"


class PLE:
    def __init__(self):
        names = {k: f"{LM}layers.1.ple.{v}" for k, v in dict(kp="key_proj.weight", vp="value_proj.weight", nk="norm_key.weight",
                 nq="norm_query.weight", nc="norm_conv.weight", cv="conv1d.weight").items()}
        self.w = {k: v.float() for k, v in fetch_many(list(names.values())).items()}
        self.w = {k: self.w[names[k]] for k in names}
        self.hist = torch.zeros(9, HC * DIM)          # last 9 normed gated values (dilation 3, kernel 4)

    def gn(self, x, w):
        g = x.reshape(-1, HC, DIM)
        return (g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + 1e-6)).reshape(-1, HC * DIM) * (1 + w)

    def prepare(self, tokens):
        """the part of the term that depends on the tokens only (key and value of the n-gram embedding): it runs while the NPU still computes layer 0.
        The projection weights are bf16 in the checkpoint, so a bf16 matmul reads half the bytes (the host is memory-bound here) and its inputs are exact."""
        w = self.w
        emb = ngram_embed(tokens)
        if PLE_BF16:
            if "kp_b" not in w:
                w["kp_b"], w["vp_b"] = w["kp"].to(bf), w["vp"].to(bf)
            eb = emb.to(bf)
            return self.gn((eb @ w["kp_b"].t()).float(), w["nk"]).reshape(HC, DIM), (eb @ w["vp_b"].t()).float()
        return self.gn(emb @ w["kp"].t(), w["nk"]).reshape(HC, DIM), emb @ w["vp"].t()

    def finish(self, h, kv):
        w = self.w
        key, value = kv
        query = self.gn(h.float(), w["nq"]).reshape(HC, DIM)
        gate = (key * query).sum(-1, keepdim=True) / math.sqrt(DIM)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = (torch.sigmoid(gate) * value).reshape(1, HC * DIM)          # [1,8192]
        gvn = self.gn(gv, w["nc"])
        taps = torch.cat([self.hist[0:1], self.hist[3:4], self.hist[6:7], gvn])           # t-9, t-6, t-3, t
        conv = F.silu((taps * w["cv"].squeeze(1).t()).sum(0, keepdim=True))
        self.hist = torch.cat([self.hist[1:], gvn])
        return (gv + conv).to(bf)

    def __call__(self, h, tokens):
        return self.finish(h, self.prepare(tokens))


# ---------------------------------------------------------------- build
def build(n_layers, plan):
    global CUR
    layers = []
    t0 = time.time()
    ex = lambda *s: tuple(torch.zeros(*a, dtype=bf) for a in s)
    for i in range(n_layers):
        lin = i % 4 != 3
        ap, mp = f"{LM}layers.{i}.", f"{LM}layers.{i}.mlp."
        hcn = lambda kind: {k: f"{LM}layers.{i}.{kind}_hyper_connection.{v}" for k, v in dict(hn="hc_norm.weight", hd="input_mix_weight_down.weight",
                            hu="input_mix_weight_up.weight", hb="block_inject_weight.weight").items()}
        if lin:
            an = dict(qkv="linear_attn.in_proj_qkv.weight", z="linear_attn.in_proj_z.weight", o="linear_attn.out_proj.weight", a="linear_attn.in_proj_a.weight",
                      b="linear_attn.in_proj_b.weight", A="linear_attn.A_log", dt="linear_attn.dt_bias", cw="linear_attn.conv1d.weight", nw="linear_attn.norm.weight")
        else:
            an = dict(q="self_attn.q_proj.weight", k="self_attn.k_proj.weight", v="self_attn.v_proj.weight", o="self_attn.o_proj.weight",
                      qn="self_attn.q_norm.weight", kn="self_attn.k_norm.weight")
            if qsa():
                an.update(iqk="self_attn.indexer.index_qk_proj.weight", iqn="self_attn.indexer.q_layernorm.weight", ikn="self_attn.indexer.k_layernorm.weight")
        mn = dict(gu="mlp.experts.gate_up_proj", dn="mlp.experts.down_proj", gate="mlp.gate.weight", sg="mlp.shared_expert.gate_proj.weight",
                  su="mlp.shared_expert.up_proj.weight", sd="mlp.shared_expert.down_proj.weight", seg="mlp.shared_expert_gate.weight")
        got = fetch_many([ap + v for v in {**an, **mn}.values()] + [v for kind in ("attn", "mlp") for v in hcn(kind).values()])
        pick = lambda d, pre=ap: {k: got[pre + v] for k, v in d.items()}
        A, Mo = pick(an), pick(mn)
        hA = {k: got[v] for k, v in hcn("attn").items()}
        hM = {k: got[v] for k, v in hcn("mlp").items()}
        int8_mlp = plan["experts"][str(i)] == "int8w"
        h0 = torch.zeros(1, HC * DIM, dtype=bf)
        CUR = (i, "a")
        run_i = None
        fusedm = False
        if lin and FUSE and SPARSE:
            CUR = (i, "m"); fusedm = True
            run_m, nb_m = make(LinFused, (A, Mo), (hA, hM), (ATT8, int8_mlp), (h0, torch.zeros(8192, 3, dtype=bf), torch.zeros(NV, KD, VD, dtype=bf)))
            run_a, nb_a = None, 0
            st = (torch.zeros(8192, 3, dtype=bf).to(DEV), torch.zeros(NV, KD, VD, dtype=bf).to(DEV))
        elif lin:
            run_a, nb_a = make(LinAttn, A, hA, ATT8, (h0, torch.zeros(8192, 3, dtype=bf), torch.zeros(NV, KD, VD, dtype=bf)))
            st = (torch.zeros(8192, 3, dtype=bf).to(DEV), torch.zeros(NV, KD, VD, dtype=bf).to(DEV))
        else:
            z = lambda *s: torch.zeros(*s, dtype=bf)
            z8 = lambda *s: torch.zeros(*s, dtype=F8)
            kv8 = KVW == "fp8"
            if qsa():
                CUR = (i, "i")
                if QSA_SEG:
                    nc_, ch_ = n_kv_chunks(), LMAX // n_kv_chunks(); sb_ = ch_ // IDX_RATIO; i64 = lambda: torch.zeros(1, dtype=torch.int64)
                    f32_ = lambda *s: torch.zeros(*s, dtype=torch.float32)
                    run_i, nb_i = make(QSAPrep, A, hA, False, (h0, z(IDX_RATIO, IDX_D), z(sb_, IDX_D), i64(), i64(), z(1, ROT), z(1, ROT), z(1, ROT), z(1, ROT)))
                    sc_ = seg_chunks(nc_, ch_); nseg_ = nc_ // sc_
                    CUR = (i, "s"); run_s, nb_s = make(QSAScore, None, None, False, (z(IDX_H, IDX_D),) + tuple(z(sb_, IDX_D) for _ in range(sc_)) + tuple(z(1, ch_) for _ in range(sc_)))
                    run_t = {}
                    for n_ in thr_sizes(nseg_):
                        CUR = (i, f"t{n_}"); run_t[n_], nb_t = make(thr_class(n_), None, None, False, tuple(f32_(IDX_BUDGET // IDX_RATIO) for _ in range(n_))); nb_s += nb_t
                    CUR = (i, "k"); run_k, nb_k = make(QSAMask, None, None, False, (f32_(sb_ * sc_), f32_(1)) + tuple(z(1, ch_) for _ in range(sc_)))
                    nb_i += nb_s + nb_k
                    run_i = (run_i, run_s, run_t, run_k)
                elif QSA_KB:
                    kbx = (torch.zeros(IDX_RATIO, dtype=torch.int64), torch.zeros(1, dtype=torch.int64), z(1, ROT), z(1, ROT))
                    run_i, nb_i = make(QSAIndexKB, A, hA, False, (h0, z(LMAX, IDX_D), z(LMAX // IDX_RATIO, IDX_D), OHX(), kbx[0], kbx[1], z(1, LMAX), z(1, ROT), z(1, ROT), kbx[2], kbx[3]))
                    CUR = (i, "w")
                    run_w, nb_w = make(QSAWriteKB, A, hA, False, (h0, z(LMAX, IDX_D), z(LMAX // IDX_RATIO, IDX_D), OHX(), kbx[0], kbx[1], kbx[2], kbx[3]))
                else:
                    run_i, nb_i = make(QSAIndex, A, hA, False, (h0, z(LMAX, IDX_D), OHX(), z(1, LMAX), z(1, ROT), z(1, ROT), z(LMAX // IDX_RATIO, ROT), z(LMAX // IDX_RATIO, ROT)))
                    CUR = (i, "w")
                    run_w, nb_w = make(QSAWrite, A, hA, False, (h0, z(LMAX, IDX_D), OHX()))
                if not QSA_SEG:
                    nb_i += nb_w
                    run_i = (run_i, run_w)
                CUR = (i, "a")
            else:
                run_i, nb_i = None, 0
            if kv8:
                nc = n_kv_chunks(); ch = LMAX // nc
                run_a, nb_a = make(FA8Pre, A, hA, ATT8, (h0, z(1, ROT), z(1, ROT)))
                CUR = (i, "c")
                zq = z(NKV, NQ // NKV, HD)
                run_c, nb_c = make(FA8Chunk, None, None, False, (zq, z8(NKV, HD), z8(NKV, HD), z(NKV, 1), z(NKV, 1), torch.zeros(ch, 1, 1, dtype=torch.bool), z(1, ch),
                                                                  z8(*kv8_shape(ch)), z8(*kv8_shape(ch)), z(ch, NKV, 1), z(ch, NKV, 1)))
                f32 = lambda *s: torch.zeros(*s, dtype=torch.float32)
                pex = (h0, z(1, NQ * HD)) + tuple(f32(NKV, NQ // NKV, 1) for _ in range(2 * nc)) + tuple(f32(NKV, NQ // NKV, HD) for _ in range(nc))
                if FUSE and SPARSE:
                    CUR = (i, "m"); fusedm = True
                    run_m, nb_m = make(FA8PostMoe, (A, Mo), (hA, hM), (ATT8, int8_mlp), pex)
                    run_p, nb_p = None, 0
                else:
                    CUR = (i, "p")
                    run_p, nb_p = make(FA8Post, A, hA, ATT8, pex)
                nb_a += nb_c + nb_p
                run_a = (run_a, run_c, run_p)
                st = ()
                for _ in range(nc):
                    st = st + (z8(*kv8_shape(ch)).to(DEV), z8(*kv8_shape(ch)).to(DEV), z(ch, NKV, 1).to(DEV), z(ch, NKV, 1).to(DEV))
            else:
                run_a, nb_a = make(FullAttn, A, hA, ATT8, (h0, z(NKV, LMAX, HD), z(NKV, LMAX, HD), OHX(), z(1, LMAX), z(1, ROT), z(1, ROT)))
                st = (z(NKV, LMAX, HD).to(DEV), z(NKV, LMAX, HD).to(DEV))
            nb_a += nb_i
            if qsa():
                if QSA_SEG:
                    st = st + (z(IDX_RATIO, IDX_D).to(DEV),) + tuple(z(LMAX // n_kv_chunks() // IDX_RATIO, IDX_D).to(DEV) for _ in range(n_kv_chunks()))
                else:
                    st = st + (z(LMAX, IDX_D).to(DEV),) + ((z(LMAX // IDX_RATIO, IDX_D).to(DEV),) if QSA_KB else ())
        if not fusedm:
            CUR = (i, "m")
            run_m, nb_m = make(MoeSparse if SPARSE else Moe, Mo, hM, int8_mlp, (h0,))
        layers.append(dict(lin=lin, run_a=run_a, run_i=run_i, run_m=run_m, fusedm=fusedm, st=list(st)))
        LOG(f"layer {i} {'lin' if lin else 'full'} mlp={'int8' if int8_mlp else 'bf16'} device {(nb_a + nb_m) / 2**20:.0f}MiB total {time.time() - t0:.0f}s")
        del got, A, Mo
    return layers


def OHX():
    return torch.zeros(1, dtype=torch.int64) if KVW in ("index", "fp8") else torch.zeros(LMAX, 1, dtype=bf)


def write_mask(pos):
    m = torch.zeros(1, LMAX, 1, dtype=torch.bool); m[0, pos, 0] = True
    return m


def ik_index():
    return 4 * n_kv_chunks() if KVW == "fp8" else 2        # position of the QSA index-key cache in a full layer's state list


def rope_inputs(pos):
    f = pos * (1.0 / (1e7 ** (torch.arange(0, ROT, 2).float() / ROT)))
    e = torch.cat([f, f])
    if KVW in ("index", "fp8"):
        oh = torch.tensor([pos])
    else:
        oh = torch.zeros(LMAX, 1, dtype=bf); oh[pos] = 1
    mk = torch.full((1, LMAX), -1e4, dtype=bf); mk[0, :pos + 1] = 0
    return oh, mk, e.cos()[None].to(bf), e.sin()[None].to(bf)


_BROPE = {}


def block_rope():
    """cos/sin of the first position of every 4-token block (device-resident, built once per LMAX)"""
    if LMAX not in _BROPE:
        f = torch.arange(0, LMAX, IDX_RATIO)[:, None] * (1.0 / (1e7 ** (torch.arange(0, ROT, 2).float() / ROT)))[None]
        e = torch.cat([f, f], -1)
        _BROPE[LMAX] = (e.cos().to(bf).to(DEV), e.sin().to(bf).to(DEV))
    return _BROPE[LMAX]


_NOHIT = {}


def _skipped_chunk():
    """partial softmax of a chunk that lies wholly after the current position: weight exp(m - M) = 0, so it adds nothing"""
    if "v" not in _NOHIT:
        _NOHIT["v"] = (torch.full((NKV, NQ // NKV, 1), -3e4).to(DEV), torch.zeros(NKV, NQ // NKV, 1).to(DEV), torch.zeros(NKV, NQ // NKV, HD).to(DEV))
    return _NOHIT["v"]


def forward_token(layers, embed, ple, tokens, pos, head, want_logits=True):
    h = embed[tokens[-1]][None].repeat(1, HC).to(bf).to(DEV)
    oh, mk, c, s = [t.to(DEV) for t in rope_inputs(pos)]
    if KVW == "fp8":
        nc = n_kv_chunks(); ch = LMAX // nc
        wmh = write_mask(pos)[0]
        active = pos // ch + 1                  # chunks past the current position are wholly masked: their calls are skipped
        wm = [wmh[j * ch:(j + 1) * ch][:, :, None].to(DEV) if j < active or not QSA_CPU else None for j in range(nc)]     # [ch, 1, 1] per chunk
        mkh = rope_inputs(pos)[1]
        mk_chunks = [mkh[:, j * ch:(j + 1) * ch].to(DEV) if j < active or not QSA_CPU else None for j in range(nc)]
        dense = pos + 1 <= IDX_BUDGET + IDX_RATIO - 1      # QSA keeps every visible token up to here, so the scoring is skipped
        kbh = kb_inputs(pos) if QSA_KB and qsa() else None
        kbi = [t.to(DEV) for t in kbh] if kbh else None
        sgi = [torch.tensor([pos % IDX_RATIO]).to(DEV), torch.tensor([(pos // IDX_RATIO) % (ch // IDX_RATIO)]).to(DEV)] if QSA_SEG and qsa() else None
    for i, L in enumerate(layers):
        if i == 1 and ple is not None:
            kv = ple.prepare(tokens)                                   # host work while layer 0 runs on the NPU
            hc_ = h.cpu()
            h = (hc_.float() + ple.finish(hc_, kv).float()).to(bf).to(DEV)
        if L["lin"]:
            if L.get("fusedm"):
                out = L["run_m"](h, *L["st"])
                h, L["st"][0], L["st"][1] = out
                continue
            h, L["st"][0], L["st"][1] = L["run_a"](h, *L["st"])
        else:
            m2 = mk_chunks if KVW == "fp8" else mk
            ik = ik_index()
            side = []                            # the FA pre-program queued while the host scores the blocks (it does not need the mask)
            thunk = (lambda L=L, h=h: L["run_a"][0](h, c, s)) if KVW == "fp8" else None
            if L.get("run_i") and QSA_SEG:
                m2 = qsa_seg_run(L["run_i"], L, h, pos, nc, ch, active, mk_chunks, c, s, sgi, kbi, dense, i, kbh, thunk, side)
            elif L.get("run_i"):
                run_i, run_w = L["run_i"] if isinstance(L["run_i"], tuple) else (L["run_i"], None)
                if QSA_KB:
                    if dense and run_w is not None:
                        L["st"][ik], L["st"][ik + 1] = run_w(h, L["st"][ik], L["st"][ik + 1], oh, *kbi[:2], *kbi[2:])
                    else:
                        out = run_i(h, L["st"][ik], L["st"][ik + 1], oh, kbi[0], kbi[1], mk, c, s, kbi[2], kbi[3])
                        m2, L["st"][ik], L["st"][ik + 1] = list(out[:-2]), out[-2], out[-1]
                elif KVW == "fp8" and dense and run_w is not None:
                    L["st"][ik] = run_w(h, L["st"][ik], oh)
                    L["st"][ik] = L["st"][ik][0] if isinstance(L["st"][ik], (list, tuple)) else L["st"][ik]
                else:
                    out = run_i(h, L["st"][ik], oh, mk, c, s, *block_rope())
                    m2, L["st"][ik] = (list(out[:-1]) if KVW == "fp8" else out[0]), out[-1]
            if KVW == "fp8":
                pre, chunk, post = L["run_a"]
                qh, gate, kq, vq, ksn, vsn = side[0] if side else pre(h, c, s)
                ms, ls, os_, st = [], [], [], L["st"]
                for j in range(nc):
                    if j >= active:
                        m_, l_, o_ = _skipped_chunk()
                    else:
                        m_, l_, o_, st[4 * j], st[4 * j + 1], st[4 * j + 2], st[4 * j + 3] = chunk(qh, kq, vq, ksn, vsn, wm[j], m2[j], *st[4 * j:4 * j + 4])
                    ms.append(m_); ls.append(l_); os_.append(o_)
                h = (post or L["run_m"])(h, gate, *ms, *ls, *os_)
                h = h[0] if isinstance(h, (list, tuple)) else h
                if L.get("fusedm"):
                    continue
            else:
                h, L["st"][0], L["st"][1] = L["run_a"](h, L["st"][0], L["st"][1], oh, m2, c, s)
        h = L["run_m"](h)
        h = h[0] if isinstance(h, (list, tuple)) else h
    if not want_logits:
        return None
    out = head(h)
    return (out[0] if isinstance(out, (list, tuple)) else out).cpu().float()[0]


if __name__ == "__main__":
    prompt = sys.argv[1] if len(sys.argv) > 1 else "The capital of France is"
    n_new = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    n_layers = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    plan = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen4_plan42.json")))
    from tokenizers import Tokenizer
    tok = Tokenizer.from_str(_get("tokenizer-compat/tokenizer.json", "bytes=0-").decode())
    ids = tok.encode(prompt).ids
    LOG("prompt ids", ids)
    embed = fetch(LM + "embed_tokens.weight")
    LOG("embed loaded", tuple(embed.shape))
    layers = build(n_layers, plan)
    Wh = fetch_many([LM + "hyper_connection_mixer." + v for v in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight")] + ["lm_head.weight"])
    head_run, _ = make(Head, dict(lm=Wh["lm_head.weight"], hn=Wh[LM + "hyper_connection_mixer.hc_norm.weight"], hd=Wh[LM + "hyper_connection_mixer.input_mix_weight_down.weight"],
                                  hu=Wh[LM + "hyper_connection_mixer.input_mix_weight_up.weight"]), None, False, (torch.zeros(1, HC * DIM, dtype=bf),))
    ple = PLE() if n_layers > 1 else None
    toks, out_ids, t_dec = [], [], []
    for pos in range(len(ids) + n_new - 1):
        toks.append(ids[pos] if pos < len(ids) else out_ids[-1])
        t0 = time.time()
        logits = forward_token(layers, embed, ple, toks, pos, head_run)
        if pos >= len(ids) - 1:
            out_ids.append(int(logits.argmax()))
            t_dec.append(time.time() - t0)
            LOG("token", out_ids[-1], repr(tok.decode(out_ids)), f"{t_dec[-1] * 1000:.0f}ms")
        if pos + 1 >= LMAX:
            break
    print(json.dumps(dict(prompt=prompt, output=tok.decode(out_ids), ids=out_ids, ms_per_token=sum(t_dec) / max(len(t_dec), 1) * 1000)), flush=True)


def cache_ngram_table(threads=8):
    """download every n-gram shard once into the local source cache (41 GB) so PLE lookups never touch the network"""
    names = [ngram_name(i) for i in range(NGRAM_SHARDS)]
    with ThreadPoolExecutor(threads) as ex:
        for i, _ in enumerate(ex.map(lambda n: len(fetch(n)), names)):
            print("ngram shard", i, flush=True)
