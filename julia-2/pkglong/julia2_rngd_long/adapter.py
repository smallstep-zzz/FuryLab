# SPDX-License-Identifier: Apache-2.0
"""Julia-2 decision interface with long prompts (up to 32768 tokens): probabilities per option, no generation.

Prompts longer than the verified limit are rejected, never truncated. Image, audio and live inputs are not included."""
import json
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from threading import RLock
from time import perf_counter

from . import prompt as P

MAX_QUESTIONS = 8
MAX_TOKENS = 32768
HOST_WORK = ['prompt rendering and tokenization', 'softmax over the option codes']
SOURCE_WEIGHTS_SHA256 = 'c3ca206b91e7e490221ee85b098141e26f89ded2987510c82aeb84d6821994a2'


class InvalidInput(ValueError):
    """A request rejected entirely by CPU input checks."""


def _digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _inspect(root, weights_dir=None):
    if weights_dir is not None:
        raise ValueError('This standalone release includes its model weights')
    root = Path(root).resolve()
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest.get('format') != 'FXB_EX' or manifest.get('standalone') is not True:
        raise ValueError('Expected a standalone FXB_EX package')
    config = json.loads((root / 'runtime_config.json').read_text())
    if config.get('schema') != 'julia2.long-runtime.v1' or config.get('source_weights_sha256') != SOURCE_WEIGHTS_SHA256:
        raise ValueError('Unsupported Julia-2 long runtime contract')
    for name, receipt in manifest['files'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or path.is_symlink():
            raise ValueError('Package path escapes its root')
        if path.stat().st_size != receipt['size'] or (path.stat().st_size < (1 << 28) and _digest(path) != receipt['sha256']):
            raise ValueError('Packaged payload differs: ' + name)
    weights = root / 'weights' / 'model.safetensors'
    if _digest(weights) != config['packaged_weights_sha256']:
        raise ValueError('Packaged weights differ')
    from importlib import import_module
    sources = config['project_sources']
    base = root / 'python'
    for name, digest in sources.items():
        if _digest(base / name) != digest:
            raise ValueError('Bundled runtime source differs: ' + name)
    return config, root


class Adapter:
    @staticmethod
    def preflight(root, weights_dir=None):
        _inspect(root, weights_dir)

    def __init__(self, root, report_dir, stack, weights_dir=None):
        import os
        self.config, self.root = _inspect(root, weights_dir)
        self.max_tokens = self.config['max_tokens']
        self._tokenizer_dir = self.root / 'tokenizer'
        self._tok = None
        self._lock = RLock()
        self.last_evidence = None
        os.environ.setdefault('FURIOSA_GRAPH_AUDIT_PATH', str(Path(report_dir) / 'compiler_graphs.jsonl'))
        from fxbex.replay import replay
        self.stats = stack.enter_context(replay(self.root))
        from .engine import Engine
        started = perf_counter()
        self.engine = Engine(self.root / 'weights')
        self.engine.warmup()
        self.load_seconds = perf_counter() - started

    def memory_summary(self):
        return dict(context_capacity=self.engine.seq.capacity, kv_page_size=self.engine.seq.page_size,
                    weight_copies_on_npu=2, physical_allocated_bytes=None,
                    scope='logical contract only; execution workspace and physical HBM unmeasured')

    def _tokenizer(self):
        if self._tok is None:
            from tokenizers import AddedToken, Tokenizer
            self._tok = Tokenizer.from_file(str(self._tokenizer_dir / 'tokenizer.json'))
            config = json.loads((self._tokenizer_dir / 'tokenizer_config.json').read_text())
            have = {a['id'] for a in json.loads((self._tokenizer_dir / 'tokenizer.json').read_text()).get('added_tokens', [])}
            extra = [AddedToken(v['content'], special=True, normalized=False)
                     for k, v in sorted(config.get('added_tokens_decoder', {}).items(), key=lambda kv: int(kv[0]))
                     if int(k) not in have]
            if extra:
                self._tok.add_special_tokens(extra)
        return self._tok

    def validate_predict_inputs(self, payload):
        """CPU-only checks; returns [(name, ids, options)]."""
        if not isinstance(payload, dict) or set(payload) != {'state', 'questions'}:
            raise InvalidInput('Use {"state": text-or-JSON, "questions": {name: {type, instructions, criteria}}}')
        questions = payload['questions']
        if not isinstance(questions, dict) or not 1 <= len(questions) <= MAX_QUESTIONS:
            raise InvalidInput('questions must be an object with 1..%d entries' % MAX_QUESTIONS)
        state = payload['state']
        if not isinstance(state, (str, dict, list)) or state in ('', {}, []):
            raise InvalidInput('state must be a non-empty string, object or list')
        prepared = []
        for name, question in questions.items():
            if (not isinstance(question, dict) or set(question) - {'type', 'instructions', 'criteria'}
                    or question.get('type') not in P.TYPES or not isinstance(question.get('instructions', ''), (str, dict, list))):
                raise InvalidInput('question %r needs type choice|score|noul, instructions and criteria' % name)
            try:
                options = P.options_for(question)
            except (ValueError, KeyError, TypeError) as error:
                raise InvalidInput('question %r: %s' % (name, error)) from error
            text = P.render(state, question['type'], question.get('instructions', ''), options)
            ids = self._tokenizer().encode(text, add_special_tokens=False).ids
            if len(ids) > self.max_tokens:
                raise InvalidInput('question %r renders to %d tokens; this release accepts at most %d (no truncation)'
                                   % (name, len(ids), self.max_tokens))
            prepared.append((name, ids, options))
        return prepared

    def predict(self, payload):
        try:
            return self._predict(payload)
        except InvalidInput as error:
            return dict(valid=False, error=str(error))

    def _predict(self, payload):
        import torch
        with self._lock:
            started = perf_counter()
            prepared = self.validate_predict_inputs(payload)
            all_logits = self.engine.logits_many([ids for _, ids, _ in prepared])
            results, tokens = {}, {}
            for (name, ids, options), logits in zip(prepared, all_logits):
                probs = torch.softmax(logits[:len(options)], 0).tolist()
                best = max(range(len(options)), key=probs.__getitem__)
                results[name] = dict(answer=options[best][0], probabilities={k: p for (k, _), p in zip(options, probs)},
                                     prompt_tokens=len(ids))
                tokens[name] = len(ids)
            wall = perf_counter() - started
            self.last_evidence = dict(questions=len(prepared), wall_seconds=wall, prompt_tokens=tokens,
                                      max_tokens=self.max_tokens, compiler_calls=self.stats.compile_calls,
                                      replay_hits=self.stats.replay_hits)
            return dict(valid=True, results=results, seconds=wall, max_tokens=self.max_tokens,
                        host_work=list(HOST_WORK),
                        execution_scope='all 24 layers and readout on NPU (64-token chunks + single-token tail); tokenization and softmax on CPU')
