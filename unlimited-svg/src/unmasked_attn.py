"""SAM global attention without its [N, N] relative-position mask (FURYNO5_ISSUES #11).

SAM adds bias(i, j) = rel_h[i, row(j)] + rel_w[i, col(j)] to the scores. That is the dot product of
[rel_h(i), rel_w(i)] with the one-hot [row(j), col(j)], so it folds into q.k: q gets 2*side more
channels, k gets the one-hots, and sdpa runs with no mask. Same values, no 5D broadcast add.
"""
import torch
import torch.nn.functional as F


def _forward(attn):
    from_rel = attn.forward.__globals__['add_decomposed_rel_pos']

    def forward(x):
        B, H, W, _ = x.shape
        n = attn.num_heads
        qkv = attn.qkv(x).reshape(B, H * W, 3, n, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * n, H * W, -1).unbind(0)
        rel_h, rel_w = from_rel(q, attn.rel_pos_h, attn.rel_pos_w, (H, W), (H, W))
        d = q.shape[-1]
        e = d + H + W
        rows = torch.eye(H, dtype=q.dtype, device=q.device).repeat_interleave(W, 0)  # key j -> one-hot of its row
        cols = torch.eye(W, dtype=q.dtype, device=q.device).repeat(H, 1)  # key j -> one-hot of its column
        # sdpa divides by sqrt(e); the original scales q.k by d**-0.5 and adds the bias unscaled
        qe = torch.cat([q * d ** -0.5, rel_h.reshape(B * n, H * W, H), rel_w.reshape(B * n, H * W, W)], -1) * e ** 0.5
        ke = torch.cat([k, rows.expand(B * n, -1, -1), cols.expand(B * n, -1, -1)], -1)
        x = F.scaled_dot_product_attention(qe.view(B, n, H * W, e), ke.view(B, n, H * W, e), v.view(B, n, H * W, -1))
        x = x.view(B, n, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        return attn.proj(x)
    return forward


def unmask_global_attention(sam, windows=False):
    """Swap the forward of every global (window_size 0) rel-pos block, and with ``windows`` the window
    blocks too (their attention runs per 14x14 window, so the fold is the same); returns how many."""
    done = 0
    for block in sam.blocks:
        if (windows or block.window_size == 0) and block.attn.use_rel_pos:
            block.attn.forward = _forward(block.attn)
            done += 1
    return done


def _window_forward(blk, H, W):
    """Window block with partition/unpartition as one-hot matmuls instead of pad + 6D permute + slice
    (the SDK fails "no axes for hole" on that pattern next to attention, FURYNO5_ISSUES #16). Exact:
    each output picks one input (or 0 for padding)."""
    s = blk.window_size
    Hp, Wp = -(-H // s) * s, -(-W // s) * s
    nw = (Hp // s) * (Wp // s)
    r, c = torch.meshgrid(torch.arange(Hp), torch.arange(Wp), indexing="ij")
    # window-major order: (window row, window col, row in window, col in window)
    r = r.view(Hp // s, s, Wp // s, s).permute(0, 2, 1, 3).reshape(-1)
    c = c.view(Hp // s, s, Wp // s, s).permute(0, 2, 1, 3).reshape(-1)
    real = (r < H) & (c < W)
    P = torch.zeros(nw * s * s, H * W, dtype=blk.norm1.weight.dtype)
    P[real.nonzero().squeeze(1), (r * W + c)[real]] = 1
    blk.register_buffer("window_gather", P)  # a state buffer: replay refuses constants over 1 MiB

    def forward(x):
        B, _, _, C = x.shape
        shortcut = x
        x = (blk.window_gather @ blk.norm1(x).reshape(B, H * W, C)).view(B * nw, s, s, C)
        x = blk.attn(x)
        x = (blk.window_gather.t() @ x.reshape(B, nw * s * s, C)).view(B, H, W, C)
        x = shortcut + x
        return x + blk.mlp(blk.norm2(x))
    return forward


def matmul_windows(sam, H, W):
    """Swap every window block's forward for the one-hot matmul partition; returns how many."""
    done = 0
    for blk in sam.blocks:
        if blk.window_size > 0:
            blk.forward = _window_forward(blk, H, W)
            done += 1
    return done


def _padded_window_forward(blk, extra):
    """Window block padded to `extra` more whole windows per side than SAM needs. The added windows hold
    only padding, so every real window (grid starts at 0) and every real output is unchanged; the
    window count changes from 5x5 (the 1024px shape the SDK fails on, FURYNO5_ISSUES #16) to 6x6."""
    s = blk.window_size
    F_ = torch.nn.functional

    def forward(x):
        B, H, W, C = x.shape
        Hp, Wp = (-(-H // s) + extra) * s, (-(-W // s) + extra) * s
        shortcut = x
        x = F_.pad(blk.norm1(x), (0, 0, 0, Wp - W, 0, Hp - H))
        x = x.view(B, Hp // s, s, Wp // s, s, C).permute(0, 1, 3, 2, 4, 5).reshape(-1, s, s, C)
        x = blk.attn(x)
        x = x.view(B, Hp // s, Wp // s, s, s, C).permute(0, 1, 3, 2, 4, 5).reshape(B, Hp, Wp, C)[:, :H, :W]
        x = shortcut + x
        return x + blk.mlp(blk.norm2(x))
    return forward


def pad_windows(sam, extra=1):
    """Swap every window block's forward for the extra-padded one; returns how many."""
    done = 0
    for blk in sam.blocks:
        if blk.window_size > 0:
            blk.forward = _padded_window_forward(blk, extra)
            done += 1
    return done
