import sys, collections, torch
sys.path.insert(0, "/work/julia2/fhaport")
import julia2_fha as A
from compiler_engine.chunked_linear import install_chunked_linears
m = A.build_model()
shapes = collections.Counter(f"{x.in_features}x{x.out_features}" for x in m.modules() if isinstance(x, torch.nn.Linear))
print("Linear shapes (count):", dict(shapes))
m = install_chunked_linears(m, padded=True, linear_factory=lambda name: (lambda x, w, b: torch.nn.functional.linear(x, w, b)))
kinds = collections.Counter(L.block_type for L in m.model.layers); print(kinds, "lm_head", type(m.lm_head).__name__, m.lm_head.out_features)
print("max_position_embeddings", m.config.max_position_embeddings, "kv heads", m.config.num_key_value_heads, "head_dim", m.model.layers[3].self_attn.head_dim)
