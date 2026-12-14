"""fxbX bundled adapter for the Qwen4-35B-A3B whole-graph pack (packaged as python/qwen4_rngd/adapter.py by qwen4_package.py).
Text chat, one request at a time. Reuses qwen4_engine.Engine, qwen4_daemon.Slots (prefix cache for multi-turn) and the chunk prefill programs.
The options in `chat_options` are passed by fxbX >= 0.10.22; older runtimes call chat(messages, max_new_tokens) and get greedy text."""
import json, os, re, struct, sys, time, uuid
from pathlib import Path

ENGINE_FILES = ("qwen4_port.py", "qwen4_engine.py", "qwen4_daemon.py", "qwen4_chunk.py", "qwen4_chunk_engine.py", "qwen4_weights.py")
STOP_EXTRA = 248044   # <|endoftext|>
AUTO_MAX = 4096       # output limit when the caller gives none
FUNCTION = re.compile(r"\s*<function=([^>\n]+)>(.*)</function>\s*", re.S)
PARAMETER = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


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


def template_messages(messages):
    """validated copy in the form the chat template reads (tool call arguments as objects)"""
    bad = ValueError("messages must be a non-empty list of {role: system|user|assistant|tool, content: string}")
    if not isinstance(messages, list) or not messages:
        raise bad
    out = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant", "tool") or not isinstance(m.get("content"), str):
            raise bad
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for call in m["tool_calls"]:
                fn = call.get("function", call)
                args = fn.get("arguments") or {}
                args = json.loads(args) if isinstance(args, str) else args
                if not isinstance(args, dict) or not isinstance(fn.get("name"), str):
                    raise ValueError("tool_calls need a function name and object arguments")
                calls.append(dict(call, function=dict(name=fn["name"], arguments=args)))
            m["tool_calls"] = calls
        out.append(m)
    return out


def parse_tool_call(text, tools):
    """'<function=name><parameter=k>v</parameter></function>' -> OpenAI tool call, or None if it is not one"""
    found = FUNCTION.fullmatch(text)
    if not found:
        return None
    name, body = found.group(1).strip(), found.group(2)
    types = {}
    for tool in tools or []:
        fn = tool.get("function", tool)
        if fn.get("name") == name:
            types = {k: v.get("type") for k, v in ((fn.get("parameters") or {}).get("properties") or {}).items()}
    args = {}
    for key, value in PARAMETER.findall(body):
        key = key.strip()
        if types.get(key) != "string":          # the template writes non-strings as JSON
            try:
                value = json.loads(value)
            except ValueError:
                pass
        args[key] = value
    return dict(id="call_" + uuid.uuid4().hex[:24], type="function", function=dict(name=name, arguments=json.dumps(args, ensure_ascii=False)))


class Splitter:
    """turns generated token ids into reasoning / content / tool calls, emitting the text as it grows"""
    def __init__(self, tokenizer, thinking, tools, on_token=None):
        ids = tokenizer.convert_tokens_to_ids
        self.tok, self.tools, self.on_token = tokenizer, tools, on_token
        self.think_end, self.tool_open, self.tool_close = ids("</think>"), ids("<tool_call>"), ids("</tool_call>")
        self.section = "reasoning" if thinking else "content"
        self.ids, self.sent = [], 0
        self.text = {"reasoning": "", "content": ""}
        self.tool_calls, self.call = [], None

    def _decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

    def _emit(self, final):
        text = self._decode(self.ids)
        if not final:
            text = text.rstrip("�")        # half of a multi-byte character
        text = text.strip()
        if len(text) > self.sent:
            piece, self.sent = text[self.sent:], len(text)
            self.text[self.section] += piece
            if self.on_token:
                self.on_token({"reasoning_content" if self.section == "reasoning" else "content": piece})

    def _new_section(self, name):
        self._emit(True)
        self.section, self.ids, self.sent = name, [], 0

    def push(self, token):
        if self.call is not None:
            if token == self.tool_close:
                raw = self._decode(self.call)
                parsed = parse_tool_call(raw, self.tools)
                if parsed:
                    self.tool_calls.append(parsed)
                else:                            # malformed: hand the text back instead of losing it
                    self.ids += self.call
                    self._emit(False)
                self.call = None
            else:
                self.call.append(token)
        elif token == self.think_end and self.section == "reasoning":
            self._new_section("content")
        elif token == self.tool_open and self.tools:
            if self.section == "reasoning":
                self._new_section("content")
            self._emit(True)
            self.call = []
        else:
            self.ids.append(token)
            self._emit(False)

    def finish(self):
        if self.call:                            # cut off inside a tool call
            self.ids += self.call
        self._emit(True)


class Adapter:
    chat_options = ("temperature", "top_p", "top_k", "seed", "tools", "reasoning_effort", "enable_thinking", "on_token", "auto_max_tokens")

    @staticmethod
    def preflight(root, weights_dir=None):
        man = json.loads((root / "pack/manifest.json").read_text())
        if man.get("schema") != "qwen4-35b-a3b.whole-graph-pack.v1":
            raise ValueError("Unknown Qwen4 pack schema")
        missing = [k for k in man["programs"] if not (root / f"pack/programs/{k}.runnable").is_file()]
        chunk = root / "pack/chunk/manifest.json"
        if chunk.is_file():
            missing += ["chunk/" + k for k in json.loads(chunk.read_text())["programs"] if not (root / f"pack/chunk/programs/{k}.runnable").is_file()]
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
        weights = None
        if (root / "pack/recipe.json").is_file():      # no weights in the package: rebuild them once from the original files
            import hashlib, qwen4_weights
            from fxbex.settings import cache_root
            key = hashlib.sha256((root / "pack/recipe.json").read_bytes()).hexdigest()[:16]
            out = Path(os.environ.get("QWEN4_WEIGHTS_DIR") or cache_root() / "qwen4-weights") / key
            weights = qwen4_weights.materialize(root / "pack", folder, out)
        engine = qwen4_engine.Engine(str(root / "pack"), weights)
        self.slots = qwen4_daemon.Slots(engine, 1)
        if (root / "pack/chunk/manifest.json").is_file():
            import qwen4_chunk_engine
            self.slots.chunk = qwen4_chunk_engine.Chunked(engine)
        self.requests = 0

    def _prompt(self, messages, tools=None, reasoning_effort=None, enable_thinking=None):
        extra = {k: v for k, v in dict(tools=tools, reasoning_effort=reasoning_effort, enable_thinking=enable_thinking).items() if v is not None}
        return list(self.tokenizer.apply_chat_template(template_messages(messages), add_generation_prompt=True, tokenize=True, return_dict=False, **extra))

    def validate_chat_inputs(self, messages, max_new_tokens, **options):
        """CPU only. fxbX >= 0.10.11 calls this before dispatch, so a rejected request keeps the session alive."""
        if max_new_tokens is not None and (type(max_new_tokens) is not int or max_new_tokens < 1):
            raise ValueError("max_new_tokens must be a positive integer")
        number = lambda name, low, high: name not in options or (type(options[name]) in (int, float) and low <= options[name] <= high)
        if not (number("temperature", 0, 2) and number("top_p", 0, 1) and number("top_k", 0, 1 << 20)) or type(options.get("seed", 0)) is not int:
            raise ValueError("temperature must be 0..2, top_p 0..1, top_k >= 0, seed an integer")
        tools = options.get("tools")
        if tools is not None and (not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools)):
            raise ValueError("tools must be a list of function definitions")
        ids = self._prompt(messages, tools, options.get("reasoning_effort"), options.get("enable_thinking"))
        limit = self.slots.limit
        if len(ids) + (max_new_tokens or 1) > limit:      # never truncate silently
            raise ValueError(f"prompt ({len(ids)} tokens) + max_new_tokens ({max_new_tokens or 1}) exceeds the {limit}-token context")
        return ids

    def _sampler(self, temperature=0, top_p=1.0, top_k=0, seed=None):
        import torch
        if not temperature:
            return lambda logits: int(logits.argmax())
        generator = torch.Generator()
        generator.manual_seed(seed) if seed is not None else generator.seed()

        def sample(logits):
            values, index = torch.as_tensor(logits).float().topk(min(int(top_k) or 1024, len(logits)))
            probs = torch.softmax(values / temperature, -1)
            if top_p < 1:
                probs = probs * ((probs.cumsum(-1) - probs) < top_p)      # keeps the token that crosses top_p
            return int(index[torch.multinomial(probs, 1, generator=generator)])
        return sample

    def chat(self, messages, max_new_tokens=32, temperature=0, top_p=1.0, top_k=0, seed=None, tools=None, reasoning_effort=None,
             enable_thinking=None, on_token=None):
        options = dict(temperature=temperature, top_p=top_p, top_k=top_k, seed=0 if seed is None else seed, tools=tools,
                       reasoning_effort=reasoning_effort, enable_thinking=enable_thinking)
        ids = self.validate_chat_inputs(messages, max_new_tokens, **options)
        if max_new_tokens is None:
            max_new_tokens = min(AUTO_MAX, self.slots.limit - len(ids))
        opens, closes = (self.tokenizer.convert_tokens_to_ids(t) for t in ("<think>", "</think>"))
        thinking = opens in ids[-3:] and closes not in ids[-3:]      # the template ends an open think block, or <think></think> when effort is off
        out_stream = Splitter(self.tokenizer, thinking, tools, on_token)
        pick = self._sampler(temperature, top_p, top_k, seed)
        stop = {self.tokenizer.eos_token_id, STOP_EXTRA}
        self.requests += 1
        rid, saved, count, finish = self.requests, self.slots.stats["prefix_tokens_saved"], 0, "stop"
        started = time.perf_counter()
        try:
            logits = self.slots.prefill(rid, ids)
            first = time.perf_counter()
            while True:
                token = pick(logits)
                if token in stop:
                    break
                out_stream.push(token)
                count += 1
                if count == max_new_tokens:
                    finish = "length"
                    break
                logits = self.slots.decode(rid, token)
        finally:
            self.slots.free(rid)
        out_stream.finish()
        result = {"text": out_stream.text["content"], "reasoning": out_stream.text["reasoning"], "finish_reason": finish,
                  "metrics": {"prompt_tokens": len(ids), "reused_input_tokens": self.slots.stats["prefix_tokens_saved"] - saved,
                              "output_tokens": count, "prefill_seconds": round(first - started, 3),
                              "decode_seconds": round(time.perf_counter() - first, 3)}}
        if out_stream.tool_calls:
            result["tool_calls"] = out_stream.tool_calls
        return result
