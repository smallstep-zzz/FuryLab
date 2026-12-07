"""fxbX bundled adapter for the Qwen4-35B-A3B whole-graph pack (packaged as python/qwen4_rngd/adapter.py by qwen4_package.py).
Text chat, greedy decoding, one request at a time. Reuses qwen4_engine.Engine and qwen4_daemon.Slots (prefix cache for multi-turn)."""
import json, os, struct, sys, time
from pathlib import Path

ENGINE_FILES = ("qwen4_port.py", "qwen4_engine.py", "qwen4_daemon.py")
STOP_EXTRA = 248044   # <|endoftext|>


def locate_tensors(folder, names, nbytes):
    """-> [(file, byte offset)] of each tensor in a sharded safetensors checkpoint folder; every tensor must be `nbytes` long"""
    folder = Path(folder)
    weight_map = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    headers, out = {}, []
    for name in names:
        path = folder / weight_map[name]
        if path not in headers:
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                headers[path] = (8 + n, json.loads(f.read(n)))
        start, header = headers[path]
        a, b = header[name]["data_offsets"]
        if b - a != nbytes:
            raise ValueError(f"Unexpected size of {name} in the original checkpoint")
        out.append((str(path), start + a))
    return out


class Adapter:
    @staticmethod
    def preflight(root, weights_dir=None):
        man = json.loads((root / "pack/manifest.json").read_text())
        if man.get("schema") != "qwen4-35b-a3b.whole-graph-pack.v1":
            raise ValueError("Unknown Qwen4 pack schema")
        missing = [k for k in man["programs"] if not (root / f"pack/programs/{k}.runnable").is_file()]
        if missing:
            raise ValueError(f"Missing compiled programs: {missing}")
        return {"adapter": "qwen4_rngd", "programs": len(man["programs"]), "inference_executed": False}

    def __init__(self, root, report, stack, weights_dir=None):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        os.environ.setdefault("QWEN4_PREFIX_GIB", "8")      # host RAM kept for reusing earlier prompts
        source = json.loads((root / "original_checkpoint.json").read_text())
        from transformers import AutoTokenizer
        from fxbex.hub import original_checkpoint
        import qwen4_engine, qwen4_daemon
        P = qwen4_engine.P
        if P.REVISION != source["revision"]:
            raise ValueError("Packaged runtime and original checkpoint reference name different revisions")
        # the n-gram embedding table is not packaged: fxbX downloads the original files (first run) and checks every SHA-256
        folder = original_checkpoint(source)
        parts = locate_tensors(folder, [P.ngram_name(i) for i in range(P.NGRAM_SHARDS)], P.SHARD_ROWS * P.NGRAM_ROW_BYTES)
        P.NGRAM_LOCAL.update(enumerate(parts))
        self.tokenizer = AutoTokenizer.from_pretrained(str(root / "tokenizer"), local_files_only=True)
        self.slots = qwen4_daemon.Slots(qwen4_engine.Engine(str(root / "pack")), 1)
        self.requests = 0

    def validate_chat_inputs(self, messages, max_new_tokens):
        """CPU only. fxbX >= 0.10.11 calls this before dispatch, so a rejected request keeps the session alive."""
        if not isinstance(messages, list) or not messages or any(
                not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant") or not isinstance(m.get("content"), str) for m in messages):
            raise ValueError("messages must be a non-empty list of {role: system|user|assistant, content: string}")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        ids = list(self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=False))
        limit = self.slots.limit
        if len(ids) + max_new_tokens > limit:      # never truncate silently
            raise ValueError(f"prompt ({len(ids)} tokens) + max_new_tokens ({max_new_tokens}) exceeds the {limit}-token context")
        return ids

    def chat(self, messages, max_new_tokens=32):
        ids = self.validate_chat_inputs(messages, max_new_tokens)
        stop = {self.tokenizer.eos_token_id, STOP_EXTRA}
        self.requests += 1
        rid, saved, out = self.requests, self.slots.stats["prefix_tokens_saved"], []
        started = time.perf_counter()
        try:
            logits = self.slots.prefill(rid, ids)
            first = time.perf_counter()
            while True:
                token = int(logits.argmax())
                if token in stop:
                    break
                out.append(token)
                if len(out) == max_new_tokens:
                    break
                logits = self.slots.decode(rid, token)
        finally:
            self.slots.free(rid)
        # the template ends the prompt with <think>: everything before </think> is reasoning, not the answer
        opens, closes = (self.tokenizer.convert_tokens_to_ids(t) for t in ("<think>", "</think>"))
        if closes in out:
            reasoning, answer = out[:out.index(closes)], out[out.index(closes) + 1:]
        else:
            reasoning, answer = (out, []) if opens in ids[-3:] else ([], out)
        decode = lambda t: self.tokenizer.decode(t, skip_special_tokens=True).strip()
        return {"text": decode(answer), "reasoning": decode(reasoning),
                "metrics": {"prompt_tokens": len(ids), "reused_input_tokens": self.slots.stats["prefix_tokens_saved"] - saved,
                            "output_tokens": len(out), "prefill_seconds": round(first - started, 3),
                            "decode_seconds": round(time.perf_counter() - first, 3)}}
