"""Reference next-token metrics of the ORIGINAL model (transformers, bf16, CPU) on qwen4_nll.py's texts.

usage: qwen4_ref.py TOKENIZER_DIR OUT.pt     (weights: memory-mapped from the raw source cache, so no anonymous RAM)
Compare a pack against it with: qwen4_nll.py PACK OUT.pt
"""
import ast, json, math, os, sys, urllib.request
import torch, transformers
from tokenizers import Tokenizer

REPO = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/849378c8db0d4537b7c6731738147378729d8920/"
SRC = os.environ.get("FF_SRC_CACHE", "/root/.cache/furyfast/src/qwen4-35b-a3b")
NG = "model.layers.1.ple.ple_embedding.ngram_embedding."
HERE = os.path.dirname(os.path.abspath(__file__))
TEXTS = next(ast.literal_eval(n.value) for n in ast.parse(open(os.path.join(HERE, "qwen4_nll.py")).read()).body
             if isinstance(n, ast.Assign) and n.targets[0].id == "TEXTS")   # one list, no SDK import


def mmap(ckpt_name, shape):
    path = os.path.join(SRC, ckpt_name)
    n = math.prod(shape)
    assert os.path.getsize(path) == n * 2, (ckpt_name, os.path.getsize(path), shape)   # all bf16
    return torch.from_file(path, shared=False, size=n, dtype=torch.bfloat16).reshape(shape)


class Sharded(torch.nn.Module):
    """The checkpoint splits the n-gram table in 128 row shards; look rows up without concatenating 41 GB."""
    def __init__(self, rows, dim):
        super().__init__()
        self.parts = [mmap(f"model.language_model.{NG[6:]}shard_{i}.weight", (rows // 128, dim)) for i in range(128)]
        self.per, self.weight = rows // 128, torch.empty(0)   # .weight: the caller only reads its device

    def forward(self, ids):
        flat = ids.flatten()
        return torch.stack([self.parts[i // self.per][i % self.per] for i in flat.tolist()]).reshape(*ids.shape, -1)


cfg = json.loads(urllib.request.urlopen(REPO + "config.json", timeout=60).read())["text_config"]
tc = transformers.Qwen4ExpTextConfig(**{k: v for k, v in cfg.items() if k != "model_type"})
tc._attn_implementation = "sdpa"
print("layer_types", sorted(set(tc.layer_types)), "rope", tc.rope_parameters, flush=True)
with torch.device("meta"):
    model = transformers.Qwen4ExpForCausalLM(tc).eval()

ng = model.model.layers[1].ple.ple_embedding
rows, dim = ng.ngram_embedding.weight.shape
ng.ngram_embedding = Sharded(rows, dim)
state, buffers = {}, {n for n, _ in model.named_buffers()}
for name, p in model.state_dict().items():
    if name.endswith("ngram_embedding.weight") or name in buffers:   # buffers are derived, rebuilt below
        continue
    ckpt = name if name.startswith("lm_head") else "model.language_model." + name[len("model."):]
    state[name] = mmap(ckpt, tuple(p.shape))
missing, unexpected = model.load_state_dict(state, assign=True, strict=False)
assert not unexpected and not set(missing) - buffers, (missing[:5], unexpected[:5])

# non-persistent buffers are not in the checkpoint: rebuild every module that still holds a meta buffer
with torch.device("cpu"):
    model.model.rotary_emb = type(model.model.rotary_emb)(tc)
    for layer in model.model.layers:
        ple = getattr(layer, "ple", None)
        if ple is not None:
            e = ple.ple_embedding
            m = sys.modules[type(e).__module__]
            e.layer_multipliers = m._build_layer_multipliers(e.unigram_vocab_size, e.ngram_size, e.ple_layer_index, e.seed)
            e.ngram_heads_vocab_sizes = torch.tensor(e.head_vocab_sizes, dtype=torch.long)
            e.ngram_heads_offsets = torch.tensor(e.head_offsets, dtype=torch.long)
left = [n for n, b in model.named_buffers() if b.is_meta]
assert not left, left

tok = Tokenizer.from_file(os.path.join(sys.argv[1], "tokenizer.json"))
out, tot, n, hit = [], 0.0, 0, 0
for t in TEXTS:
    ids = torch.tensor([tok.encode(t).ids[:127]])
    with torch.inference_mode():
        lp = model(ids, use_cache=False).logits[0, :-1].float().log_softmax(-1)
    nxt = ids[0, 1:]
    tot += -lp[torch.arange(len(nxt)), nxt].sum().item(); n += len(nxt); hit += int((lp.argmax(-1) == nxt).sum())
    out.append({"ids": ids[0], "logp": lp})
    print(f"done {len(out)}/{len(TEXTS)}  running NLL {tot / n:.4f}", flush=True)
torch.save(out, sys.argv[2])
print(f"original: positions {n}  NLL {tot / n:.4f}  perplexity {math.exp(tot / n):.2f}  next-token top-1 accuracy {hit / n * 100:.1f}%")
