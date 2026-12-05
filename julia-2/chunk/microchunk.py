"""Julia-2 청크 prefill: 마이크로 청크(C<=64) 함수형 상태 이어받기. CPU 참조 구현(NPU 모듈의 수식 기준).
FHA·FuryNo5 코드는 수정하지 않는다. 상태 형식은 FHA 순차 런타임과 같다:
 선형층: (conv[1,conv_dim,4], rec[1,Hv,dk,dv] fp32), 전체 어텐션층: 512슬롯 KV 페이지 리스트."""
import torch, torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv, torch_chunk_gated_delta_rule

PAGE = 512


def rotary(rot, pos0, c, dtype=torch.float32):
    """텍스트 위치는 T/H/W 동일 -> 위치 벡터 하나. cos/sin [1,c,rot_dim]"""
    pos = torch.arange(pos0, pos0 + c, dtype=torch.float32).reshape(1, c, 1)
    f = pos * rot.inv_freq.float()
    f = torch.cat((f, f), -1)
    return (f.cos() * rot.attention_scaling).to(dtype), (f.sin() * rot.attention_scaling).to(dtype)


def new_states(model):
    st = []
    for L in model.model.layers:
        if L.block_type == "linear_attention":
            a = L.linear_attn
            st.append([torch.zeros(1, a.conv_dim, a.conv_kernel_size), torch.zeros(1, a.num_v_heads, a.head_k_dim, a.head_v_dim)])
        else:
            st.append([])  # 페이지 리스트: [(K,V),...]
    return st


def linear_chunk(L, x, conv, rec):
    """x[1,C,H] -> (x, conv, rec). 선형 상태는 청크 사이 이어받는다."""
    a = L.linear_attn
    c = x.shape[1]
    h = L.input_layernorm(x)
    mixed = a.in_proj_qkv(h).transpose(1, 2)                      # [1,conv_dim,C]
    z = a.in_proj_z(h).reshape(1, c, a.num_v_heads, a.head_v_dim)
    b, aa = a.in_proj_b(h), a.in_proj_a(h)
    full = torch.cat((conv[:, :, 1:], mixed), -1)
    # 창: 이전 3개 + 새 C개. c==1이면 FHA와 동일(history=cat(conv[1:],new)). c>1은 새 상태=마지막 4.
    w = a.conv1d.weight[:, 0].float()
    out = sum(full[:, :, t:t + c].float() * w[:, t:t + 1] for t in range(a.conv_kernel_size))
    new_conv = full[:, :, -a.conv_kernel_size:]
    out = F.silu(out.to(mixed.dtype)).transpose(1, 2)              # [1,C,conv_dim]
    q, k, v = torch.split(out, (a.key_dim, a.key_dim, a.value_dim), -1)
    q = q.reshape(1, c, a.num_k_heads, a.head_k_dim); k = k.reshape(1, c, a.num_k_heads, a.head_k_dim)
    v = v.reshape(1, c, a.num_v_heads, a.head_v_dim)
    r = a.num_v_heads // a.num_k_heads
    if r > 1:
        q = q.repeat_interleave(r, 2); k = k.repeat_interleave(r, 2)
    beta = b.sigmoid()
    g = -a.A_log.float().exp() * F.softplus(aa.float() + a.dt_bias)
    core, rec = torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=rec, output_final_state=True,
                                             use_qk_l2norm_in_kernel=True)
    core = a.norm(core.reshape(-1, a.head_v_dim), z.reshape(-1, a.head_v_dim)).reshape(1, c, -1)
    x = x + a.out_proj(core)
    x = x + L.mlp(L.post_attention_layernorm(x))
    return x, new_conv, rec


def _page_attn(q, k, v, mask, scaling, groups):
    k, v = repeat_kv(k, groups), repeat_kv(v, groups)
    s = torch.matmul(q.float(), k.float().transpose(2, 3)) * scaling
    if mask is not None:
        s = s + mask
    m = s.amax(-1, keepdim=True)
    w = torch.exp(s - m)
    return m, w.sum(-1, keepdim=True), torch.matmul(w, v.float())


def full_chunk(L, x, pages, pos0, cos, sin):
    """x[1,C,H], pages=[(K,V)...](각 [1,kv,512,hd]); 청크는 페이지 경계를 넘지 않는다(512 % C == 0 가정, C<=64)."""
    at = L.self_attn
    c = x.shape[1]
    h = L.input_layernorm(x)
    q, gate = at.q_proj(h).reshape(1, c, -1, 2 * at.head_dim).chunk(2, -1)
    q = at.q_norm(q).transpose(1, 2)
    k = at.k_norm(at.k_proj(h).reshape(1, c, -1, at.head_dim)).transpose(1, 2)
    v = at.v_proj(h).reshape(1, c, -1, at.head_dim).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    off = pos0 % PAGE
    assert off + c <= PAGE, "청크가 페이지 경계를 넘음"
    if off == 0:
        z = torch.zeros(1, k.shape[1], PAGE, at.head_dim)
        pages = pages + [(z, z.clone())]
    kp, vp = pages[-1]
    onehot = torch.zeros(PAGE, c); onehot[torch.arange(off, off + c), torch.arange(c)] = 1   # 위치 원핫 [512,C]
    keep = 1 - onehot.sum(1).reshape(1, 1, PAGE, 1)
    nk = kp * keep + torch.einsum("sc,bhcd->bhsd", onehot, k.float())
    nv = vp * keep + torch.einsum("sc,bhcd->bhsd", onehot, v.float())
    mask = torch.full((1, 1, c, PAGE), float("-inf"))
    for i in range(c):
        mask[:, :, i, :off + i + 1] = 0                            # 인과 + 이전 슬롯
    acc = _page_attn(q, nk, nv, mask, at.scaling, at.num_key_value_groups)
    for pk, pv in pages[:-1]:                                      # 이전 페이지: 전부 보임, 마스크 없음
        b = _page_attn(q, pk, pv, None, at.scaling, at.num_key_value_groups)
        m = torch.maximum(acc[0], b[0]); wa, wb = torch.exp(acc[0] - m), torch.exp(b[0] - m)
        acc = (m, acc[1] * wa + b[1] * wb, acc[2] * wa + b[2] * wb)
    o = (acc[2] / acc[1]).to(gate.dtype).transpose(1, 2).reshape(1, c, -1)
    x = x + at.o_proj(o * torch.sigmoid(gate.reshape(1, c, -1)))
    x = x + L.mlp(L.post_attention_layernorm(x))
    return x, pages[:-1] + [(nk, nv)]


def run(model, ids, states, pos0, chunk=64, rot=None):
    """ids를 chunk 크기로 이어받으며 처리하고 마지막 hidden을 반환. pos0 이후 이어쓰기 가능."""
    rot = rot or model.model.rotary_emb
    x = None; p = pos0; i = 0
    while i < len(ids):
        c = min(chunk, len(ids) - i, PAGE - p % PAGE)
        t = torch.tensor([ids[i:i + c]])
        x = model.model.embed_tokens(t)
        cos, sin = rotary(rot, p, c)
        for li, L in enumerate(model.model.layers):
            st = states[li]
            if L.block_type == "linear_attention":
                x, st[0], st[1] = linear_chunk(L, x, st[0], st[1])
            else:
                x, states[li] = full_chunk(L, x, st, p, cos, sin)
        p += c; i += c
    return x, p


def logits(model, x):
    return model.lm_head(model.model.norm(x[:, -1:]))[0, 0]
