# SPDX-License-Identifier: Apache-2.0
"""Julia-2 long-prompt engine: 64-token chunk prefill + sequential single-token path (FHA qwen35 runtime).

The caller owns the NPU lease and any compile/replay context. Prompts are never truncated."""
import os
from . import chunk_runtime as R
from .model import build_model

MAX_TOKENS = 32768
CAPACITY = MAX_TOKENS + 64
CHUNK = R.C


class Engine:
    def __init__(self, weights_dir):
        import torch
        os.environ['FURIOSA_REQUIRE_NPU'] = '1'
        torch.set_num_threads(8)
        from compiler_engine.qwen35_paged_runtime import QwenPagedRuntime
        self.torch = torch
        self.seq = QwenPagedRuntime(build_model(weights_dir), capacity=CAPACITY, page_size=R.PAGE)
        self.chunk = R.ChunkRuntime(build_model(weights_dir), 'furiosa:0', seq_rt=self.seq)
        self.saved = None

    def _sync(self):
        from furiosa.torch import current_stream
        sync = getattr(current_stream(self.torch.device('furiosa:0')), 'synchronize', None)
        if callable(sync):
            sync()

    def _adopt(self):
        """Make the chunk runtime follow the sequential runtime's state objects."""
        c, s = self.chunk, self.seq
        c.states, c.position, c.consumed = s.states, s.position, s.consumed_ids

    def _run(self, ids, final):
        """Process ids from the current position: 64-token chunks while aligned, the rest one token at a time;
        returns logits of the last token when final=True (the last token always uses the sequential path)."""
        c, s = self.chunk, self.seq
        body = ids[:-1] if final else ids
        i = 0
        while c.position % CHUNK == 0 and i + CHUNK <= len(body):
            c.chunk(body[i:i + CHUNK])
            i += CHUNK
        s.position, s.consumed_ids, s.states = c.position, c.consumed, c.states
        for token in body[i:]:
            s.step(int(token), return_logits=False)
        if not final:
            self._adopt()
            return None
        return s.step(int(ids[-1]), return_logits=True)

    def logits(self, ids):
        """255 readout logits (float32) of one prompt."""
        self.chunk.reset()
        return self._run(list(ids), True)

    def logits_many(self, prompts):
        """Several prompts that share a leading token run: the shared chunk-aligned prefix is computed once."""
        prompts = [list(p) for p in prompts]
        if len(prompts) == 1:
            return [self.logits(prompts[0])]
        common = 0
        for column in zip(*prompts):
            if len(set(column)) != 1:
                break
            common += 1
        aligned = min(common, min(len(p) - 1 for p in prompts)) // CHUNK * CHUNK
        if aligned == 0:
            return [self.logits(p) for p in prompts]
        self.chunk.reset()
        self._run(prompts[0][:aligned], False)
        self.seq.save_prefix()
        out = []
        for p in prompts:
            if self.seq.restore_prefix(p) != aligned:
                raise RuntimeError('prefix checkpoint missing')
            self._adopt()
            self.seq.save_prefix()  # restore consumes the checkpoint; states are functional, so the same references stay valid
            out.append(self._run(p[aligned:], True))
        return out

    def warmup(self):
        """Touch every graph the service can use: both runtimes, page 1 and page 2 routes, prefix restore."""
        t = self.torch
        ids = t.randint(1000, 50000, (CHUNK * 2 + 3,), generator=t.Generator().manual_seed(0)).tolist()
        self.logits(ids)
        self.seq.warm_page_routes(int(ids[0]))
        self.chunk.warm_page_routes(ids[:CHUNK])
        self.logits_many([ids, ids[:CHUNK] + ids[CHUNK + 1:] + [7]])
        self._sync()
