"""Chunk prefill on top of a Qwen4 per-token pack: build the chunk programs into PACK/chunk, and run them on the engine's state.
  qwen4_chunk_engine.py build PACK [layers=40]     (compile; needs FuryNo5 and the original weights in FF_SRC_CACHE)
A chunk argument whose bytes equal a tensor of the per-token pack is stored as a reference, so the NPU holds each weight once."""
import hashlib, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from safetensors.torch import load_file, save_file
import qwen4_port as P
import qwen4_chunk as K
from qwen4_port import bf, F8, HC, DIM, HD, NQ, NKV, NV, KD, VD

C, M = K.C, K.M
LOG = P.LOG
digest = lambda v: (str(v.dtype), tuple(v.shape), hashlib.blake2b(v.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())


def build(pack, n_layers=40):
    man = json.load(open(pack + "/manifest.json"))
    P.KVW, P.LMAX = man["kv_write"], man["lmax"]
    plan = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen4_plan_all8.json")))
    nc = P.n_kv_chunks(); ch = P.LMAX // nc; sb = ch // P.IDX_RATIO; nb = sb * nc
    assert ch % C == 0 and C % M == 0 and C % P.IDX_RATIO == 0 and sb % (C // P.IDX_RATIO) == 0
    out = pack + "/chunk"
    os.makedirs(out + "/programs", exist_ok=True); os.makedirs(out + "/layers", exist_ok=True)
    progs, layers, cur = {}, {}, {}

    def hook(key, parts, slots):
        name = key[0] + ("_i8" if key[1] else "")
        if name not in progs:
            open(f"{out}/programs/{name}.runnable", "wb").write(parts["runnable"])
            progs[name] = dict(slots=slots, n=len(parts["runtime_args"]))
        i, role = P.CUR
        args = []
        for j, v in enumerate(parts["runtime_args"]):
            if j in slots:
                continue
            ref = cur["have"].get(digest(v))
            if ref is None:
                ref = f"{role}.{j}"
                cur["new"][ref] = v.detach().clone().contiguous()
                args.append([j, ref, False])
            else:
                args.append([j, ref, True])
        layers.setdefault(str(i), {})[role] = dict(program=name, args=args)

    P.HOOK = hook
    z = lambda *s: torch.zeros(*s, dtype=bf)
    z8 = lambda *s: torch.zeros(*s, dtype=F8)
    zb = lambda *s: torch.zeros(*s, dtype=torch.bool)
    f32 = lambda *s: torch.zeros(*s, dtype=torch.float32)
    t0 = time.time()

    def make(role, i, cls, W, hcw, int8, ex):
        P.CUR = (i, role)
        P.make(cls, W, hcw, int8, ex)
        LOG(f"layer {i} {role} {time.time() - t0:.0f}s")

    class AttScan(K.AttnScan):
        pass

    class AttScanQ(K.AttnScan):
        pass

    B = C * NQ // NKV
    Lm = P.LM
    for i in range(n_layers):
        lin = i % 4 != 3
        cur["have"] = {}
        for k, v in load_file(f"{pack}/layers/L{i:02d}.safetensors").items():
            cur["have"].setdefault(digest(v), k)
        cur["new"] = {}
        ap, mp = f"{Lm}layers.{i}.", f"{Lm}layers.{i}.mlp."
        hcn = lambda kind: {k: f"{Lm}layers.{i}.{kind}_hyper_connection.{v}" for k, v in dict(hn="hc_norm.weight", hd="input_mix_weight_down.weight",
                            hu="input_mix_weight_up.weight", hb="block_inject_weight.weight").items()}
        if lin:
            an = dict(qkv="linear_attn.in_proj_qkv.weight", z="linear_attn.in_proj_z.weight", o="linear_attn.out_proj.weight", a="linear_attn.in_proj_a.weight",
                      b="linear_attn.in_proj_b.weight", A="linear_attn.A_log", dt="linear_attn.dt_bias", cw="linear_attn.conv1d.weight", nw="linear_attn.norm.weight")
        else:
            an = dict(q="self_attn.q_proj.weight", k="self_attn.k_proj.weight", v="self_attn.v_proj.weight", o="self_attn.o_proj.weight",
                      qn="self_attn.q_norm.weight", kn="self_attn.k_norm.weight", iqk="self_attn.indexer.index_qk_proj.weight",
                      iqn="self_attn.indexer.q_layernorm.weight", ikn="self_attn.indexer.k_layernorm.weight")
        mn = dict(gu="mlp.experts.gate_up_proj", dn="mlp.experts.down_proj", gate="mlp.gate.weight", sg="mlp.shared_expert.gate_proj.weight",
                  su="mlp.shared_expert.up_proj.weight", sd="mlp.shared_expert.down_proj.weight", seg="mlp.shared_expert_gate.weight")
        got = P.fetch_many([ap + v for v in {**an, **mn}.values()] + [v for kind in ("attn", "mlp") for v in hcn(kind).values()])
        A = {k: got[ap + v] for k, v in an.items()}
        Mo = {k: got[ap + v] for k, v in mn.items()}
        hA = {k: got[v] for k, v in hcn("attn").items()}
        hM = {k: got[v] for k, v in hcn("mlp").items()}
        h = z(C, HC * DIM)
        if lin:
            make("pre", i, K.LinPre, A, hA, P.ATT8, (h, z(8192, 3)))
            make("core", i, K.LinCore, None, None, False, (z(NV, C, KD), z(NV, C, KD), z(NV, C, VD), z(NV, C), z(NV, C), z(NV, KD, VD)))
            make("post", i, K.LinPost, A, hA, P.ATT8, (h, z(NV, C, VD), z(C, NV, VD), z(C, HC)))
        else:
            # every example input is its own tensor object: one object passed twice gets bound as one input
            make("pre", i, K.AttnPre, A, hA, P.ATT8, (h, z(C, 64), z(C, 64)))
            qh = lambda: z(NKV, B, HD)
            new = lambda: (z8(C, NKV, HD), z8(C, NKV, HD), z(C, NKV, 1), z(C, NKV, 1))       # kq, vq, ksn, vsn
            kv = lambda: (z8(ch, NKV, HD), z8(ch, NKV, HD), z(ch, NKV, 1), z(ch, NKV, 1))
            make("write", i, K.KVWrite, None, None, False, (zb(ch // C, 1, 1, 1),) + new() + kv())
            make("scan", i, AttScan, None, None, False, (qh(), z(1, 1, ch)) + kv())
            make("scanq", i, AttScanQ, None, None, False, (qh(), z(1, B, ch)) + kv())
            part = lambda: (f32(NKV, B, 1), f32(NKV, B, 1), f32(NKV, B, HD))
            make("self", i, K.AttnSelf, None, None, False, (qh(),) + new() + (z(1, B, C),))
            make("merge", i, K.AttnMerge, None, None, False, part() + part())
            make("post", i, K.AttnPost, A, hA, P.ATT8, (h, z(C, NQ * HD), f32(NKV, B, 1), f32(NKV, B, HD)))
            make("qkeys", i, K.QsaKeys, A, hA, False, (h, z(C, 64), z(C, 64), z(C // P.IDX_RATIO, 64), z(C // P.IDX_RATIO, 64)))
            make("qwrite", i, K.QsaWrite, None, None, False, (zb(sb // (C // P.IDX_RATIO), 1, 1), z(C // P.IDX_RATIO, P.IDX_D), z(sb, P.IDX_D)))
            make("qscore", i, K.QsaScore, None, None, False, (z(C, P.IDX_H, P.IDX_D),) + tuple(z(sb, P.IDX_D) for _ in range(nc)))
            make("qmask", i, K.QsaMask, None, None, False, (z(C, sb), z(C, ch), z(C, ch)))
        make("moe", i, K.MoeChunk, Mo, hM, plan["experts"][str(i)] == "int8w", (z(M, HC * DIM),))
        if cur["new"]:
            save_file(cur["new"], f"{out}/layers/L{i:02d}.safetensors")
        LOG(f"layer {i} stored {sum(v.numel() * v.element_size() for v in cur['new'].values()) / 2**20:.0f} MiB of new weights")
        del got, A, Mo
    json.dump(dict(schema="qwen4-35b-a3b.chunk.v1", chunk=C, moe_tokens=M, n_layers=n_layers, programs=progs, layers=layers),
              open(out + "/manifest.json", "w"), indent=1)
    LOG("chunk pack built", out, f"{time.time() - t0:.0f}s")


class Chunked:
    """runs C prompt tokens through every layer of an Engine, updating the same per-request state the single-token path uses"""
    def __init__(self, eng):
        import furiosa.torch as ft
        root = eng.root + "/chunk"
        man = json.load(open(root + "/manifest.json"))
        assert man["chunk"] == C and man["moe_tokens"] == M and man["n_layers"] == len(eng.layers), "chunk pack was built for another shape"
        self.eng, self.size = eng, C
        progs = {k: (ft.Runnable(ft.ir.Runnable.deserialize(open(f"{root}/programs/{k}.runnable", "rb").read())).to(eng.dev), v["slots"], v["n"])
                 for k, v in man["programs"].items()}
        self.layers = []
        for i in range(len(eng.layers)):
            path = f"{root}/layers/L{i:02d}.safetensors"
            new = {k: v.to(eng.dev) for k, v in load_file(path).items()} if os.path.exists(path) else {}
            L = {}
            for role, spec in man["layers"][str(i)].items():
                prog, slots, n = progs[spec["program"]]
                args = [None] * n
                for j, ref, shared in spec["args"]:
                    args[j] = eng.dev_args[i, ref] if shared else new[ref]

                def run(*ins, prog=prog, slots=slots, args=args):
                    a = list(args)
                    for k, j in enumerate(slots):
                        a[j] = ins[k]
                    o = prog(*a)
                    return o if isinstance(o, (list, tuple)) else (o,)
                L[role] = run
            self.layers.append(L)
        d = eng.dev
        self.nc = P.n_kv_chunks(); self.ch = P.LMAX // self.nc
        B = self.B = C * NQ // NKV
        causal = torch.arange(C)[None, :] <= torch.arange(C).repeat_interleave(NQ // NKV)[:, None]
        self.causal = torch.where(causal, 0.0, -1e4).to(bf)[None]
        self.causal_dev = self.causal.to(d)

    def prefill(self, tokens, s0):
        """tokens: the request's ids up to and including this chunk (len == s0 + C, s0 a multiple of C)"""
        eng, d, ch, nc = self.eng, self.eng.dev, self.ch, self.nc
        assert s0 % C == 0 and len(tokens) == s0 + C
        h = eng.embed[torch.tensor(tokens[s0:])].repeat(1, HC).to(bf).to(d)
        pos = torch.arange(s0, s0 + C)
        freq = 1.0 / (1e7 ** (torch.arange(0, P.ROT, 2).float() / P.ROT))
        angle = lambda p: torch.cat([p[:, None] * freq, p[:, None] * freq], -1)
        cos, sin = angle(pos).cos().to(bf).to(d), angle(pos).sin().to(bf).to(d)
        bpos = pos[::P.IDX_RATIO]
        bc, bs = angle(bpos).cos().to(bf).to(d), angle(bpos).sin().to(bf).to(d)
        cj, off = s0 // ch, s0 % ch
        onehot = lambda n, at: (torch.arange(n) == at)
        kvm = onehot(ch // C, off // C)[:, None, None, None].to(d)
        qbm = onehot(ch // P.IDX_RATIO // (C // P.IDX_RATIO), off // C)[:, None, None].to(d)
        dense = s0 + C <= P.IDX_BUDGET + P.IDX_RATIO - 1      # every visible token is kept up to here
        old_chunks = (s0 + ch - 1) // ch                      # KV chunks holding positions before this chunk
        if dense:
            positions = torch.arange(ch)[None, :]
            masks = [torch.where(positions + j * ch < s0, 0.0, -1e4).to(bf)[None].to(d) for j in range(old_chunks)]
            selfm = self.causal_dev
        else:
            bvalid, tail, old = K.qsa_host(s0, C, P.LMAX)
        keep_cache = None
        for i, (L, E) in enumerate(zip(self.layers, eng.layers)):
            st = E["st"]
            if i == 1:
                h = (h.cpu().float() + ple_chunk(eng.ple, h.cpu().float(), tokens, C)).to(bf).to(d)
            if E["lin"]:
                qq, kk, vv, beta, g, zz, inj, st[0] = L["pre"](h, st[0])
                o, st[1] = L["core"](qq, kk, vv, beta, g, st[1])
                h, = L["post"](h, o, zz, inj)
            else:
                qh, gate, kq, vq, ksn, vsn = L["pre"](h, cos, sin)
                if not dense:
                    ik = P.ik_index()
                    iq, rows = L["qkeys"](h, cos, sin, bc, bs)
                    st[ik + 1 + cj], = L["qwrite"](qbm, rows, st[ik + 1 + cj])
                    sc, = L["qscore"](iq, *[st[ik + 1 + j] for j in range(nc)])
                    keep = K.qsa_keep(sc.cpu().float(), bvalid)
                    sb = ch // P.IDX_RATIO
                    masks = [L["qmask"](keep[:, j * sb:(j + 1) * sb].contiguous().to(d), tail[:, j * ch:(j + 1) * ch].contiguous().to(d),
                                        old[:, j * ch:(j + 1) * ch].expand(C, ch).contiguous().to(d))[0] for j in range(old_chunks)]
                    selfm = K.qsa_self(keep.float(), s0, C, tail.float()).to(d)
                else:
                    ik = P.ik_index()
                    _, rows = L["qkeys"](h, cos, sin, bc, bs)
                    st[ik + 1 + cj], = L["qwrite"](qbm, rows, st[ik + 1 + cj])
                acc = L["self"](qh, kq, vq, ksn, vsn, selfm)
                for j in range(old_chunks):      # chunks after this one hold nothing visible
                    acc = L["merge"](*acc, *L["scan" if dense else "scanq"](qh, masks[j], *st[4 * j:4 * j + 4]))
                h, = L["post"](h, gate, acc[1], acc[2])
                st[4 * cj:4 * cj + 4] = L["write"](kvm, kq, vq, ksn, vsn, *st[4 * cj:4 * cj + 4])
            # MoE, M tokens per call
            parts = h.cpu().split(M)
            h = torch.cat([L["moe"](p.contiguous().to(d))[0].cpu() for p in parts]).to(d)


def ple_chunk(ple, h, tokens, n):
    """the PLE term of layer 1 for the last n tokens (same math and history as qwen4_port.PLE, batched)"""
    w = ple.w
    base = len(tokens) - n
    rows = [P.ngram_rows(tokens[max(0, base + k + 1 - 4):base + k + 1]) for k in range(n)]    # only the last 3 tokens matter
    need = sorted({r for rr in rows for r in rr if r not in P._row_cache})
    with P.ThreadPoolExecutor(16) as ex:
        for r, v in zip(need, ex.map(P.ngram_row, need)):
            P._row_cache[r] = v
    emb = torch.stack([torch.cat([P._row_cache[r] for r in rr]) for rr in rows]).float()
    key = ple.gn(emb @ w["kp"].t(), w["nk"]).reshape(n, HC, DIM)
    value = emb @ w["vp"].t()
    query = ple.gn(h, w["nq"]).reshape(n, HC, DIM)
    gate = (key * query).sum(-1, keepdim=True) / DIM ** 0.5
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gv = (torch.sigmoid(gate) * value[:, None, :]).reshape(n, HC * DIM)      # gate [n, HC, 1], value [n, DIM]
    gvn = ple.gn(gv, w["nc"])
    seq = torch.cat([ple.hist, gvn])                                     # 9 earlier + n new
    taps = torch.stack([seq[0:n], seq[3:n + 3], seq[6:n + 6], seq[9:]], 1)          # [n, 4, H]: t-9, t-6, t-3, t
    conv = torch.nn.functional.silu((taps * w["cv"].squeeze(1).t()[None]).sum(1))
    ple.hist = seq[-9:].clone()
    return gv + conv


if __name__ == "__main__":
    if sys.argv[1] == "build":
        import furiosa.torch as ft
        ft.config.set_cpu_fallback(False); ft.set_fusion(8); ft.set_mesh_kind(ft.MeshKind.Single())
        build(os.path.abspath(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 40)
