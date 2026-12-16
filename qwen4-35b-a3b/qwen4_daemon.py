"""No5 daemon adapter for the Qwen4-35B-A3B whole-graph engine (bench/qwen4_engine.py). One NPU, one engine, many requests.

Protocol (same as smallllm/npu_daemon.py and no5_fha_daemon.py; plugin = no5_vllm, unchanged):
  ("info",)                -> {"max_context", "vocab", "max_requests"}
  ("prefill", rid, [ids])  -> float32 logits [V] of the last prompt token
  ("decode",  rid, tok)    -> float32 logits [V] for the next token (tok = the token the scheduler just sampled)
  ("free",    rid)         -> None
Each request owns its device state (30 linear-attention conv/recurrent states, 10 KV caches, PLE history, token list); idle requests are swapped to host memory and long prompt prefixes are cached there (see Slots).
The engine runs one request at a time, so before every call the request's state is swapped into the engine by reference (no copy).
usage (SDK python):  qwen4_daemon.py PACKDIR SOCKET            env NO5_AUTHKEY, QWEN4_MAX_REQUESTS (default 8)
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch

HC_DIM = None


class Slots:
    """Per-request state + two host-memory features (the NPU calls are serial, so these are where the host RAM helps):
    - swap: only `resident` requests keep their state on the device; the least recently used one is copied to the host and restored when it is called again,
      so vLLM may run more requests than the device holds.
    - prefix cache: the state after a prompt (and every PREFIX_STRIDE tokens of a long one) is kept on the host under the hash of its tokens; a prompt that
      starts with a cached one restores that state and prefills only the rest (a 262144-token prefill is ~5 hours)."""
    def __init__(self, eng, max_requests):
        import qwen4_port as P
        from collections import OrderedDict
        self.P, self.eng, self.live = P, eng, OrderedDict()
        self.chunk = None                  # qwen4_chunk_engine.Chunked: several prompt tokens per call
        self.capacity, self.vocab = P.LMAX, eng.head_vocab
        self.limit = min(P.LMAX, int(os.environ.get("QWEN4_MAX_CONTEXT", P.LMAX)))   # longest request served (a lower cap than the compiled length)
        # device bytes per request: 30 linear-attention states (conv 8192x3 + recurrent 32x128x128) + 10 KV caches (+ QSA index keys beyond 2048)
        self.per_request = 30 * (8192 * 3 + 32 * 128 * 128) * 2 + 10 * self.capacity * ((2 * 2 * (256 + 2)) if P.KVW == "fp8" else 2 * 2 * 256 * 2) + ((10 * self.capacity // P.IDX_RATIO * 128 * 2 if P.QSA_SEG else 10 * self.capacity * 128 * 2) if P.qsa() else 0)
        budget = float(os.environ.get("QWEN4_STATE_BUDGET_GIB", "3")) * 2**30
        for L in eng.layers:               # the engine's own default state would double the KV memory: requests bring their own
            L["st"] = None
        self.resident_limit = int(os.environ.get("QWEN4_RESIDENT", 0)) or max(1, int(budget // self.per_request))
        self.max_requests = max_requests   # vLLM may admit this many; the ones beyond `resident_limit` wait on the host
        self.stride = int(os.environ.get("QWEN4_PREFIX_STRIDE", 16384))
        self.prefix_min = int(os.environ.get("QWEN4_PREFIX_MIN", 1024))
        self.prefix_budget = float(os.environ.get("QWEN4_PREFIX_GIB", "64")) * 2**30
        self.pc, self.pc_bytes = OrderedDict(), 0
        self.stats = dict(prefix_hits=0, prefix_tokens_saved=0, swaps_out=0, swaps_in=0)

    def info(self):
        return {"max_context": self.limit, "vocab": self.vocab, "max_requests": self.max_requests, "resident": self.resident_limit,
                "bytes_per_request": self.per_request, **self.stats}

    # ---- host copies of a request's device state
    def _chunks(self, n):
        P = self.P
        return ((n - 1) // (P.LMAX // P.n_kv_chunks()) + 1) if P.KVW == "fp8" else None

    def _to_host(self, st_layers, n):
        P, out = self.P, []
        nact = self._chunks(n)
        for L, st in zip(self.eng.layers, st_layers):
            if L["lin"] or nact is None:
                out.append([t.cpu() for t in st]); continue
            ch, nc, rows = P.LMAX // P.n_kv_chunks(), P.n_kv_chunks(), nact * (P.LMAX // P.n_kv_chunks())
            part = [t.cpu() if k // 4 < nact else None for k, t in enumerate(st[:4 * nc])]
            if P.QSA_SEG:        # block buffer + one block-key cache per chunk (only the filled chunks)
                rest = st[4 * nc:]
                part += [rest[0].cpu()] + [t.cpu() if j < nact else None for j, t in enumerate(rest[1:])]
            else:
                part += [t.cpu()[:rows if k == 0 else rows // P.IDX_RATIO].clone() for k, t in enumerate(st[4 * nc:])]
            out.append(part)
        return out

    def _from_host(self, snap):
        P, out = self.P, []
        for L, parts in zip(self.eng.layers, snap):
            st = list(self.eng._fresh_state(L["lin"]))
            nfull = len(st) - (2 if (not L["lin"] and P.qsa() and P.QSA_KB) else 1 if (not L["lin"] and P.qsa()) else 0)
            for k, t in enumerate(parts):
                if t is None:
                    continue
                if not L["lin"] and k >= nfull and not P.QSA_SEG:                 # index keys / block keys were stored trimmed
                    full = torch.zeros(*st[k].shape, dtype=t.dtype); full[:t.shape[0]] = t; t = full
                st[k] = t.to(self.eng.dev)
            out.append(st)
        return out

    def _nbytes(self, snap):
        return sum(t.numel() * t.element_size() for parts in snap for t in parts if t is not None)

    # ---- residency (swap)
    def _resident(self):
        return [r for r in self.live.values() if r["st"] is not None]

    def _make_room(self, keep=None):
        while len(self._resident()) >= self.resident_limit:
            victim = next(r for r in self.live.values() if r["st"] is not None and r is not keep)
            victim["snap"] = self._to_host(victim["st"], len(victim["toks"]))
            victim["st"] = None
            self.stats["swaps_out"] += 1

    def _activate(self, rid):
        r = self.live[rid]
        self.live.move_to_end(rid)
        if r["st"] is None:
            self._make_room(keep=r)
            r["st"], r["snap"] = self._from_host(r["snap"]), None
            self.stats["swaps_in"] += 1
        return r

    def _fresh(self):
        e = self.eng
        return dict(st=[list(e._fresh_state(L["lin"])) for L in e.layers], snap=None, hist=torch.zeros(9, self.P.HC * self.P.DIM), toks=[])

    def _swap_in(self, r):
        for L, s in zip(self.eng.layers, r["st"]):
            L["st"] = s                  # the request's own list: the engine mutates it in place
        self.eng.ple.hist = r["hist"]
        P_ = self.P
        P_.QM = r.setdefault("qm", {})           # host copy of the block keys follows the request (rebuilt from the device when missing)

    def _step(self, r, tok, want_logits):
        r["toks"].append(int(tok))
        out = self.eng.step(r["toks"], len(r["toks"]) - 1, want_logits)
        r["hist"] = self.eng.ple.hist
        return out

    # ---- prefix cache
    @staticmethod
    def _key(ids):
        import hashlib
        return (len(ids), hashlib.sha1(np.asarray(ids, np.int32).tobytes()).hexdigest())

    def _store(self, r, logits=None):
        n = len(r["toks"])
        key = self._key(r["toks"])
        if key in self.pc or n < self.prefix_min:
            return
        snap = self._to_host(r["st"], n)
        size = self._nbytes(snap)
        if size > self.prefix_budget:
            return
        while self.pc and self.pc_bytes + size > self.prefix_budget:
            _, old = self.pc.popitem(last=False)
            self.pc_bytes -= old["bytes"]
        self.pc[key] = dict(snap=snap, hist=r["hist"].clone(), logits=logits, bytes=size)
        self.pc_bytes += size

    def _lookup(self, ids):
        for (n, _), _e in sorted(self.pc.items(), key=lambda kv: -kv[0][0]):
            if n > len(ids):
                continue
            key = self._key(ids[:n])
            hit = self.pc.get(key)
            if hit is not None and (n < len(ids) or hit["logits"] is not None):
                self.pc.move_to_end(key)
                return n, hit
        return 0, None

    def prefill(self, rid, ids):
        if rid in self.live:
            raise ValueError("request already live")
        if len(self.live) >= self.max_requests:
            raise ValueError("no free request slot")
        if not 0 < len(ids) <= self.limit:
            raise ValueError(f"prompt length {len(ids)} outside 1..{self.limit}")
        self._make_room()
        n, hit = self._lookup(ids)
        if hit is not None:
            r = dict(st=self._from_host(hit["snap"]), snap=None, hist=hit["hist"].clone(), toks=list(ids[:n]))
            self.stats["prefix_hits"] += 1; self.stats["prefix_tokens_saved"] += n
        else:
            r = self._fresh()
        self.live[rid] = r
        if hit is not None and n == len(ids):
            return hit["logits"].copy()
        self._swap_in(r)
        out = None
        while len(r["toks"]) < len(ids) - 1:     # logits are only needed for the last prompt token
            n, c = len(r["toks"]), self.chunk.size if self.chunk else 0
            if c and n % c == 0 and n + c <= len(ids) - 1:
                r["toks"].extend(int(t) for t in ids[n:n + c])
                self.chunk.prefill(r["toks"], n)
                r["hist"] = self.eng.ple.hist
            else:
                self._step(r, ids[n], False)
            if self.stride and len(r["toks"]) % self.stride == 0:
                self._store(r)
        out = np.asarray(self._step(r, ids[-1], True).numpy(), np.float32).reshape(-1)
        self._store(r, out.copy())
        return out

    def decode(self, rid, tok):
        r = self._activate(rid)
        if len(r["toks"]) >= self.limit:
            raise ValueError("context full")
        self._swap_in(r)
        return np.asarray(self._step(r, tok, True).numpy(), np.float32).reshape(-1)

    def free(self, rid):
        self.live.pop(rid, None)

    def handle(self, m):
        try:
            op = m[0]
            if op == "info":
                return self.info()
            if op == "free":
                return self.free(m[1])
            if op == "prefill":
                return self.prefill(m[1], m[2])
            if op == "decode":
                return self.decode(m[1], m[2])
            raise ValueError(f"unknown op {op}")
        except Exception as e:           # report to the caller, keep serving the other requests
            return {"error": f"{type(e).__name__}: {e}"}


def serve(pack, path):
    from multiprocessing.connection import Listener
    import qwen4_engine as E
    eng = E.Engine(pack)
    slots = Slots(eng, int(os.environ.get("QWEN4_MAX_REQUESTS", "8")))
    key = os.environ["NO5_AUTHKEY"].encode()
    if os.path.exists(path):
        os.unlink(path)
    with Listener(path, family="AF_UNIX", authkey=key) as lis:
        os.chmod(path, 0o600)
        print("ready", path, slots.info(), flush=True)
        while True:
            with lis.accept() as c:
                try:
                    while True:
                        c.send(slots.handle(c.recv()))
                except EOFError:
                    pass


if __name__ == "__main__":
    serve(sys.argv[1], sys.argv[2])
