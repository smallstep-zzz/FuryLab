"""Qwen4-35B-A3B on ONE RNGD from whole-graph compiled programs (the SDK compiles each layer type as one graph, not per op).
  qwen4_engine.py pack PACKDIR [layers=40]            compile once per layer type, save runnables + per-layer weights (needs the source cache)
  qwen4_engine.py run  PACKDIR "prompt" [new=12] [layers=40]   load the pack (no compile, no HF weights) and decode on npu1
A pack = manifest.json + programs/*.runnable + layers/Lxx.safetensors + head.safetensors + host.safetensors (embedding, PLE weights).
Host work per token: embedding lookup, n-gram PLE (layer 1), argmax. Everything else runs on the NPU."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import qwen4_port as P
from safetensors.torch import load_file, save_file

bf = torch.bfloat16
LOG = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


def host_weights():
    """The tensors the host uses per token: embedding table and the PLE weights of layer 1."""
    ple = dict(kp="key_proj", vp="value_proj", nk="norm_key", nq="norm_query", nc="norm_conv", cv="conv1d")
    names = {"embed": P.LM + "embed_tokens.weight", **{"ple_" + k: f"{P.LM}layers.1.ple.{v}.weight" for k, v in ple.items()}}
    got = P.fetch_many(list(names.values()))
    return {k: got[v].contiguous() for k, v in names.items()}


def pack(out, n_layers):
    plan_path = os.environ.get("FF_PLAN") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen4_plan42.json")
    plan = json.load(open(plan_path))
    os.makedirs(out + "/programs", exist_ok=True); os.makedirs(out + "/layers", exist_ok=True)
    progs, layer_prog, cur_args = {}, {}, {}

    def flush(i):
        save_file(cur_args[i], f"{out}/layers/L{i:02d}.safetensors" if i != "head" else out + "/head.safetensors")
        del cur_args[i]

    def hook(key, parts, slots):
        name = "_".join(map(str, key))
        if name not in progs:
            open(f"{out}/programs/{name}.runnable", "wb").write(parts["runnable"])
            progs[name] = dict(slots=slots, n=len(parts["runtime_args"]))
        i, role = P.CUR
        layer_prog.setdefault(str(i), {})[role] = name
        d = cur_args.setdefault(i, {})
        for j, v in enumerate(parts["runtime_args"]):
            if j not in slots:
                d[f"{role}.{j}"] = v.detach().clone().contiguous()
        if role in ("m", "head"):
            flush(i)

    P.HOOK = hook
    t0 = time.time()
    layers = P.build(n_layers, plan)
    P.CUR = ("head", "head")
    LM = P.LM
    hn = LM + "hyper_connection_mixer."
    Wh = P.fetch_many([hn + v for v in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight")] + ["lm_head.weight"])
    P.make(P.Head, dict(lm=Wh["lm_head.weight"], hn=Wh[hn + "hc_norm.weight"], hd=Wh[hn + "input_mix_weight_down.weight"], hu=Wh[hn + "input_mix_weight_up.weight"]),
           None, P.HEAD8, (torch.zeros(1, P.HC * P.DIM, dtype=bf),))
    save_file(host_weights(), out + "/host.safetensors")
    man = dict(schema="qwen4-35b-a3b.whole-graph-pack.v1", n_layers=n_layers, programs=progs, layer_programs=layer_prog,
               lin=[i % 4 != 3 for i in range(n_layers)], plan=os.path.basename(plan_path), built_s=round(time.time() - t0), lmax=P.LMAX, kv_write=P.KVW, qsa_kb=P.QSA_KB, qsa_seg=P.QSA_SEG, att8=P.ATT8, head8=P.HEAD8)
    json.dump(man, open(out + "/manifest.json", "w"), indent=1)
    LOG("packed", out, f"{time.time() - t0:.0f}s")


class Engine:
    def __init__(self, root, weights=None):
        import furiosa.torch as ft
        weights = str(weights or root)      # a light package keeps the rebuilt weight files outside the pack
        # same device setup the programs were compiled under (without Single the allocator sees one slice of HBM, ~6 GiB)
        ft.config.set_cpu_fallback(False); ft.set_fusion(8); ft.set_mesh_kind(ft.MeshKind.Single())
        self.root, self.dev, self.loaded = root, P.DEV, 0
        man = json.load(open(root + "/manifest.json"))
        self.man = man
        P.KVW = man.get("kv_write", "onehot")
        P.LMAX = man.get("lmax", 128)   # KV length the programs were compiled for
        P.QSA_KB = man.get("qsa_kb", False)
        P.QSA_SEG = man.get("qsa_seg", False)
        self.head_vocab = 248320
        self.dev_args, self.cur = {}, None
        self.progs = {k: (ft.Runnable(ft.ir.Runnable.deserialize(open(f"{root}/programs/{k}.runnable", "rb").read())).to(self.dev), v["slots"], v["n"]) for k, v in man["programs"].items()}
        self.layers = []
        for i in range(man["n_layers"]):
            w = load_file(f"{weights}/layers/L{i:02d}.safetensors")
            self.cur = i
            lin = man["lin"][i]
            if i % 5 == 0 or i > 30:
                LOG("loading layer", i)
            lp = man["layer_programs"][str(i)]
            run_a = self._runner(lp["a"], "a", w) if "a" in lp else None
            if "c" in lp:        # fp8-KV attention: (pre, chunk, post) programs; the post program is None when the MoE program holds it
                run_a = (run_a, self._runner(lp["c"], "c", w), self._runner(lp["p"], "p", w) if "p" in lp else None)
            run_i = None
            if "i" in lp:
                run_i = self._runner(lp["i"], "i", w)
                if "w" in lp:     # QSA: (index, key-write-only) programs
                    run_i = (run_i, self._runner(lp["w"], "w", w))
                elif "s" in lp:   # segmented QSA: (prep, chunk score, threshold, chunk mask)
                    thrs = {int(r[1:]): self._runner(lp[r], r, w) for r in lp if r[0] == "t" and r[1:].isdigit()}
                    run_i = (run_i, self._runner(lp["s"], "s", w), thrs, self._runner(lp["k"], "k", w))
            fusedm = (lin and "a" not in lp) or (not lin and "c" in lp and "p" not in lp)
            ikn_c = [v for (c, n), v in self.dev_args.items() if c == i and n.startswith("i.") and v.numel() == P.IDX_D and v.dtype == bf] if run_i and P.QSA_SEG else []
            self.layers.append(dict(lin=lin, run_a=run_a, run_m=self._runner(lp["m"], "m", w), run_i=run_i, fusedm=fusedm, st=list(self._fresh_state(lin)), ikn_c=ikn_c))
        self.head = self._runner(man["layer_programs"]["head"]["head"], "head", load_file(weights + "/head.safetensors"))
        host = load_file(weights + "/host.safetensors")
        self.embed = host["embed"]
        self.ple = P.PLE.__new__(P.PLE)
        self.ple.w = {k: host["ple_" + k].float() for k in ("kp", "vp", "nk", "nq", "nc", "cv")}
        self.ple.hist = torch.zeros(9, P.HC * P.DIM)

    def _runner(self, key, role, w):
        prog, slots, n = self.progs[key]
        args = [None] * n
        for name, v in w.items():
            r, j = name.split(".")
            if r == role:
                try:
                    args[int(j)] = v.to(self.dev)
                except Exception:
                    LOG("device alloc failed at", name, tuple(v.shape), v.dtype, f"after {self.loaded / 2**30:.2f} GiB")
                    raise
                self.dev_args[self.cur, name] = args[int(j)]
                self.loaded += v.numel() * v.element_size()

        def run(*ins):
            a = list(args)
            for j, i in enumerate(slots):
                a[i] = ins[j]
            return prog(*a)
        return run

    def _fresh_state(self, lin):
        z = lambda *s: torch.zeros(*s, dtype=bf).to(self.dev)
        return (z(8192, 3), z(P.NV, P.KD, P.VD)) if lin else self._full_state(z)

    def _full_state(self, z):
        if P.KVW == "fp8":
            nc = P.n_kv_chunks(); ch = P.LMAX // nc
            kv = ()
            for _ in range(nc):
                kv += (torch.zeros(*P.kv8_shape(ch), dtype=P.F8).to(self.dev), torch.zeros(*P.kv8_shape(ch), dtype=P.F8).to(self.dev), z(ch, P.NKV, 1), z(ch, P.NKV, 1))
        else:
            kv = (z(P.NKV, P.LMAX, P.HD), z(P.NKV, P.LMAX, P.HD))
        if P.QSA_SEG and P.qsa():
            return kv + (z(P.IDX_RATIO, P.IDX_D),) + tuple(z(P.LMAX // P.n_kv_chunks() // P.IDX_RATIO, P.IDX_D) for _ in range(P.n_kv_chunks()))
        return kv + ((z(P.LMAX, P.IDX_D),) + ((z(P.LMAX // P.IDX_RATIO, P.IDX_D),) if P.QSA_KB else ()) if P.qsa() else ())

    def reset(self):
        for L in self.layers:
            L["st"] = list(self._fresh_state(L["lin"]))
        self.ple.hist = torch.zeros(9, P.HC * P.DIM)
        P.QM.clear()

    def step(self, tokens, pos, want_logits=True):
        return P.forward_token(self.layers, self.embed, self.ple, tokens, pos, self.head, want_logits)


def run(root, prompt, n_new):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_str(P._get("tokenizer-compat/tokenizer.json", "bytes=0-").decode())
    ids = tok.encode(prompt).ids
    t0 = time.time()
    eng = Engine(root)
    LOG("engine loaded", f"{time.time() - t0:.0f}s")
    toks, outs, tt = [], [], []
    for pos in range(len(ids) + n_new - 1):
        toks.append(ids[pos] if pos < len(ids) else outs[-1])
        t1 = time.time()
        logits = eng.step(toks, pos)
        if pos >= len(ids) - 1:
            outs.append(int(logits.argmax())); tt.append(time.time() - t1)
            LOG("token", outs[-1], repr(tok.decode(outs)), f"{tt[-1] * 1000:.0f}ms")
    print(json.dumps(dict(prompt=prompt, output=tok.decode(outs), ids=outs, ms_per_token=sum(tt) / len(tt) * 1000, tokens_per_s=len(tt) / sum(tt))), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "pack":
        pack(os.path.abspath(a[1]), int(a[2]) if len(a) > 2 else 40)
    else:
        run(os.path.abspath(a[1]), a[2], int(a[3]) if len(a) > 3 else 12)
