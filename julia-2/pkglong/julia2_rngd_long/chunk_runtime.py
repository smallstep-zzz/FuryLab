"""qwen35 계열 일반 청크 prefill 런타임(마이크로 청크 C=64). 모델 이름·readout에 의존하지 않는다.
- 선형(Gated DeltaNet) 상태 이월: conv[1,conv_dim,4], rec[1,Hv,dk,dv] fp32
- 전체 어텐션: 512슬롯 KV 페이지 리스트, 청크가 페이지 경계를 넘지 않음(512 % 64 == 0)
- 코어는 Julia-2 T=128 번들에서 검증된 NPU 친화 분해(Prep/TriInv/RecurS); HF chunk 함수는 select_scatter 때문에 컴파일 불가
- CPU 모드(device='cpu')는 같은 모듈 구성을 NPU 컴파일 없이 실행해 수식을 검증한다.
FHA·FuryNo5는 import만 하고 수정하지 않는다."""
import torch, torch.nn as nn, torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv

C, PAGE = 64, 512


class _Ident(nn.Module):  # CPU 모드에서 _NPUBlock 대신
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, *a): return self.m(*a)


class Proj(nn.Module):
    def __init__(self, layer):
        super().__init__(); self.a = layer.linear_attn
    def forward(self, x):
        a = self.a
        return (a.in_proj_qkv(x).transpose(1, 2), a.in_proj_z(x).reshape(1, C, a.num_v_heads, a.head_v_dim),
                a.in_proj_b(x), a.in_proj_a(x))


class Window(nn.Module):  # 이전 3 + 새 64 입력으로 커널 4 명시적 탭(FHA와 같은 방식)
    def __init__(self, layer):
        super().__init__(); self.a = layer.linear_attn
    def forward(self, mixed, conv):
        a = self.a
        full = torch.cat((conv[:, :, 1:], mixed), -1)
        w = a.conv1d.weight[:, 0].float()
        out = full[:, :, 0:C].float() * w[:, 0:1]
        for t in range(1, a.conv_kernel_size):
            out = out + full[:, :, t:t + C].float() * w[:, t:t + 1]
        out = F.silu(out.to(mixed.dtype)).transpose(1, 2)
        q, k, v = torch.split(out, (a.key_dim, a.key_dim, a.value_dim), -1)
        q = q.reshape(1, C, a.num_k_heads, a.head_k_dim); k = k.reshape(1, C, a.num_k_heads, a.head_k_dim)
        v = v.reshape(1, C, a.num_v_heads, a.head_v_dim)
        r = a.num_v_heads // a.num_k_heads
        if r > 1:
            q = q.repeat_interleave(r, 2); k = k.repeat_interleave(r, 2)
        return q, k, v, full[:, :, -a.conv_kernel_size:]


class Gates(nn.Module):
    def __init__(self, layer):
        super().__init__(); self.a = layer.linear_attn
    def forward(self, b, aa):
        a = self.a
        return -a.A_log.float().exp() * F.softplus(aa.float() + a.dt_bias), b.sigmoid()


class RecurS(nn.Module):  # J.Recur와 같은 식, n=1 청크, 상태 입출력
    def forward(self, q, k, kb, vb, cum, inv, intra, S):
        new_v = inv @ vb
        k_cum = inv @ (kb * cum.exp().unsqueeze(-1))
        qe = q * cum.exp().unsqueeze(-1)
        ke = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
        cd = cum[..., -1].exp()[..., None, None]
        vn = new_v[:, :, 0] - k_cum[:, :, 0] @ S
        return qe[:, :, 0] @ S + intra[:, :, 0] @ vn, S * cd[:, :, 0] + ke[:, :, 0].transpose(-1, -2) @ vn


class LinFinish(nn.Module):
    def __init__(self, layer):
        super().__init__(); self.a = layer.linear_attn; self.post = layer.post_attention_layernorm; self.mlp = layer.mlp
    def forward(self, hidden, core, z):  # core[1,H,C,dv] fp32, z[1,C,H,dv]
        a = self.a
        of = core.to(hidden.dtype).float()
        of = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + a.norm.variance_epsilon)  # 게이트 RMSNorm은 permute 전에
        o = (a.norm.weight * of.to(hidden.dtype)) * F.silu(z.permute(0, 2, 1, 3).float())
        o = o.to(hidden.dtype).transpose(1, 2).reshape(1, C, -1)
        res = hidden + a.out_proj(o)
        return res + self.mlp(self.post(res))


class AttnProj(nn.Module):
    def __init__(self, layer):
        super().__init__(); self.at = layer.self_attn
    def forward(self, x, cos, sin):
        at = self.at
        q, gate = at.q_proj(x).reshape(1, C, -1, 2 * at.head_dim).chunk(2, -1)
        q = at.q_norm(q).transpose(1, 2)
        k = at.k_norm(at.k_proj(x).reshape(1, C, -1, at.head_dim)).transpose(1, 2)
        v = at.v_proj(x).reshape(1, C, -1, at.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        return q, k, v, gate.reshape(1, C, -1)


def _attend(at, q, k, v, mask):
    k, v = repeat_kv(k, at.num_key_value_groups), repeat_kv(v, at.num_key_value_groups)
    s = torch.matmul(q.float(), k.float().transpose(2, 3)) * at.scaling + mask.float()
    m = s.amax(-1, keepdim=True)
    w = torch.exp(s - m)
    return m, w.sum(-1, keepdim=True), torch.matmul(w, v.float())


class PageUpdate(nn.Module):  # 현재 페이지에 청크 64개를 위치 원핫으로 쓰고 어텐션
    def __init__(self, layer):
        super().__init__(); self.at = layer.self_attn
    def forward(self, q, k, v, kp, vp, onehot, keep, mask):
        nk = kp * keep + torch.matmul(onehot, k)
        nv = vp * keep + torch.matmul(onehot, v)
        return (nk, nv) + _attend(self.at, q, nk, nv, mask)


class Page(nn.Module):
    def __init__(self, layer):
        super().__init__(); self.at = layer.self_attn
    def forward(self, q, kp, vp, mask):
        return _attend(self.at, q, kp, vp, mask)


class Merge(nn.Module):
    def forward(self, ma, da, na, mb, db, nb):
        m = torch.maximum(ma, mb); wa, wb = torch.exp(ma - m), torch.exp(mb - m)
        return m, da * wa + db * wb, na * wa + nb * wb


class AttnOut(nn.Module):
    def __init__(self, layer):
        super().__init__(); self.at = layer.self_attn
    def forward(self, den, num, gate):
        o = (num / den).to(gate.dtype).transpose(1, 2).reshape(1, C, -1)
        return self.at.o_proj(o * torch.sigmoid(gate))


class ResidualMLP(nn.Module):
    def __init__(self, layer):
        super().__init__(); self.post = layer.post_attention_layernorm; self.mlp = layer.mlp
    def forward(self, hidden, attn):
        res = hidden + attn
        return res + self.mlp(self.post(res))


class ChunkRuntime:
    def __init__(self, model, device="cpu", seq_rt=None, progress=None):
        from . import core_ops as J
        self.model, self.device, self.seq = model, device, seq_rt
        self.dtype = model.model.embed_tokens.weight.dtype
        if device != "cpu":
            import os; os.environ["FURIOSA_REQUIRE_NPU"] = "1"
            from compiler_engine.renegade_diffusion_compiler import _configure_fused_pes, _NPUBlock
            _configure_fused_pes(); model.to(device)
            torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 512)
            torch._dynamo.config.accumulated_recompile_limit = max(torch._dynamo.config.accumulated_recompile_limit, 2048)
            mk = lambda m, n: _NPUBlock(m.to(device), "chunk", n)
        else:
            mk = lambda m, n: _Ident(m)
        self.emb = mk(model.model.embed_tokens, "embedding")
        dk = model.config.linear_key_head_dim
        self.prep, self.tri, self.rec = mk(J.Prep(dk), "lin.prep"), mk(J.TriInv(), "lin.tri"), mk(RecurS(), "lin.rec")
        self.merge = mk(Merge(), "full.merge")
        self.layers = []
        for i, L in enumerate(model.model.layers):
            n = f"layer{i}"
            if L.block_type == "linear_attention":
                self.layers.append(("linear", dict(norm=mk(L.input_layernorm, n + ".norm"), proj=mk(Proj(L), n + ".proj"),
                                                   window=mk(Window(L), n + ".window"), gates=mk(Gates(L), n + ".gates"),
                                                   finish=mk(LinFinish(L), n + ".finish"))))
            else:
                self.layers.append(("full", dict(norm=mk(L.input_layernorm, n + ".norm"), proj=mk(AttnProj(L), n + ".proj"),
                                                 update=mk(PageUpdate(L), n + ".update"), page=mk(Page(L), n + ".page"),
                                                 out=mk(AttnOut(L), n + ".out"), finish=mk(ResidualMLP(L), n + ".finish"))))
        self.rot = model.model.rotary_emb
        self.zero_mask = self._put(torch.zeros(1, 1, C, PAGE))
        self.reset()

    def _put(self, t): return t.to(self.device)

    def reset(self):
        a0 = [L.linear_attn for L in self.model.model.layers if L.block_type == "linear_attention"][0]
        self.states = []
        for L in self.model.model.layers:
            if L.block_type == "linear_attention":
                a = L.linear_attn
                self.states.append((self._put(torch.zeros(1, a.conv_dim, a.conv_kernel_size, dtype=self.dtype)),
                                    self._put(torch.zeros(1, a.num_v_heads, a.head_k_dim, a.head_v_dim))))
            else:
                self.states.append([])
        self.position, self.consumed = 0, []
        if self.seq is not None:
            self.seq.states, self.seq.position, self.seq.consumed_ids = self.states, 0, self.consumed

    def _positions(self):
        p = self.position
        pos = torch.arange(p, p + C, dtype=torch.float32).reshape(1, C, 1)
        f = pos * self.rot.inv_freq.float().cpu(); f = torch.cat((f, f), -1)
        cos, sin = (f.cos() * self.rot.attention_scaling).to(self.dtype), (f.sin() * self.rot.attention_scaling).to(self.dtype)
        off = p % PAGE
        onehot = torch.zeros(PAGE, C, dtype=self.dtype); onehot[torch.arange(off, off + C), torch.arange(C)] = 1
        keep = (1 - onehot.float().sum(1)).reshape(1, 1, PAGE, 1).to(self.dtype)
        mask = torch.full((1, 1, C, PAGE), float("-inf"))
        for i in range(C): mask[:, :, i, :off + i + 1] = 0
        return [self._put(t) for t in (cos, sin, onehot, keep, mask)]

    @torch.no_grad()
    def chunk(self, ids):
        """정확히 64토큰, position % 64 == 0 이어야 한다(페이지 경계 미초과 보장)."""
        assert len(ids) == C and self.position % C == 0
        cos, sin, onehot, keep, mask = self._positions()
        off = self.position % PAGE
        x = self.emb(self._put(torch.tensor([ids], dtype=torch.int32 if self.device != "cpu" else torch.long)))
        for i, (kind, u) in enumerate(self.layers):
            if kind == "linear":
                conv, rec = self.states[i]
                mixed, z, b, aa = u["proj"](u["norm"](x))
                q, k, v, conv = u["window"](mixed, conv)
                g, beta = u["gates"](b, aa)
                cq, ck, ckb, cvb, ccum, cut, cint = self.prep(q, k, v, g, beta)
                core, rec = self.rec(cq, ck, ckb, cvb, ccum, self.tri(cut), cint, rec)
                x = u["finish"](x, core, z)
                self.states[i] = (conv, rec)
            else:
                pages = self.states[i]
                if off == 0:
                    shp = (1, self.model.config.num_key_value_heads, PAGE, self.model.config.head_dim)
                    pages.append((self._put(torch.zeros(shp, dtype=self.dtype)), self._put(torch.zeros(shp, dtype=self.dtype))))
                q, k, v, gate = u["proj"](u["norm"](x), cos, sin)
                kp, vp = pages[-1]
                kp, vp, m, d, n = u["update"](q, k, v, kp, vp, onehot, keep, mask)
                pages[-1] = (kp, vp)
                for a, b in pages[:-1]:
                    m, d, n = self.merge(m, d, n, *u["page"](q, a, b, self.zero_mask))
                x = u["finish"](x, u["out"](d, n, gate))
        self.position += C; self.consumed.extend(ids)
        if self.seq is not None: self.seq.position = self.position
        return x

    def prefill(self, ids, return_logits=True):
        """64의 배수 구간은 청크, 나머지(및 정렬 전)는 순차 경로(seq_rt.step)로 처리."""
        i, n = 0, len(ids)
        while i < n:
            if self.position % C == 0 and n - i >= C:
                x = self.chunk(ids[i:i + C]); i += C
            else:
                assert self.seq is not None, "나머지 토큰은 순차 런타임이 필요"
                self.seq.position, self.seq.consumed_ids, self.seq.states = self.position, self.consumed, self.states
                self.seq.step(int(ids[i]), return_logits=False); self.position = self.seq.position; i += 1
        return None

    def warm_page_routes(self, ids):
        """Capture the previous-page attention and merge graphs with a synthetic page-2 chunk (not a long-context validation)."""
        saved = self.states, self.position, self.consumed
        states = [list(x) if isinstance(x, list) else x for x in self.states]
        for pages in states:
            if isinstance(pages, list) and pages:
                pages.append(pages[-1])
        self.states, self.position, self.consumed = states, PAGE, []
        seq = self.seq
        self.seq = None
        try:
            self.chunk(list(ids))
        finally:
            self.seq = seq
            self.states, self.position, self.consumed = saved
