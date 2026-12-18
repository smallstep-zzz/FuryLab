"""ngram_embed must not keep every row it ever read: the row cache is bounded (QWEN4_ROW_CACHE_ROWS)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
import qwen4_port as P

P.ngram_rows = lambda tokens: [tokens[-1] * 16 + k for k in range(16)]                # 16 distinct rows per token, like the real table lookup
P.ngram_row = lambda r: torch.full((P.NGRAM_ROW_BYTES // 2,), float(r % 7), dtype=torch.bfloat16)
P.ROW_CACHE_MAX = 100
P._row_cache.clear()
for t in range(50):
    out = P.ngram_embed([t])
    assert out.shape == (1, 16 * P.NGRAM_ROW_BYTES // 2)
assert len(P._row_cache) == 100, len(P._row_cache)
last = P.ngram_embed([49])                       # the newest rows are still cached and give the same values
assert torch.equal(last, out)
print("row cache bounded:", len(P._row_cache))
