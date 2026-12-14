"""point the n-gram lookups at the pinned original files, as the packaged adapter does"""
import json, os
from pathlib import Path
import qwen4_port as P, qwen4_adapter as A
from fxbex.hub import original_checkpoint


def use():
    source = json.loads(Path(os.environ["QWEN4_SOURCE_JSON"]).read_text())
    folder = original_checkpoint(source)
    P.NGRAM_LOCAL.update(enumerate(A.locate_tensors(folder, [P.ngram_name(i) for i in range(P.NGRAM_SHARDS)], P.SHARD_ROWS * P.NGRAM_ROW_BYTES)))
