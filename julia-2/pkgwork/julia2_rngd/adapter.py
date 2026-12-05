# SPDX-License-Identifier: Apache-2.0
"""Julia-2 decision interface: probabilities for each option of a typed question, no generation.

Static NPU profile: prompt of at most `sequence_length` tokens (128). Longer prompts are
rejected, never truncated. Image, audio and live inputs are not part of this package.
"""
import json
from pathlib import Path
from threading import RLock
from time import perf_counter

from . import prompt as P
from .engine import Engine, inspect_root

MAX_QUESTIONS = 8
HOST_WORK = ['prompt rendering and tokenization', 'softmax over the option codes']


class InvalidInput(ValueError):
    """A request rejected entirely by CPU input checks."""


class Adapter:
    @staticmethod
    def preflight(root, weights_dir=None):
        inspect_root(root, weights_dir)

    def __init__(self, root, report_dir, stack, weights_dir=None):
        self.root = Path(root).resolve()
        inspected = inspect_root(self.root, weights_dir)
        self.length = inspected['length']
        self._tokenizer_dir = inspected['tokenizer']
        self._tok = None
        self._lock = RLock()
        self.last_evidence = None
        self.engine = Engine(self.root, stack, inspected)

    def memory_summary(self):
        states = list(self.engine.fixed.values())
        return dict(buffer_logical_bytes=sum(v.numel() * v.element_size() for v in states),
                    fixed_tensor_count=len(states), physical_allocated_bytes=None,
                    scope='resident frozen NPU state only; execution workspace and physical HBM unmeasured')

    def _tokenizer(self):
        if self._tok is None:
            from tokenizers import Tokenizer
            self._tok = Tokenizer.from_file(str(self._tokenizer_dir / 'tokenizer.json'))
            config = json.loads((self._tokenizer_dir / 'tokenizer_config.json').read_text())
            have = {a['id'] for a in json.loads((self._tokenizer_dir / 'tokenizer.json').read_text()).get('added_tokens', [])}
            from tokenizers import AddedToken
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
            if len(ids) > self.length:
                raise InvalidInput('question %r renders to %d tokens; this release accepts at most %d (no truncation)'
                                   % (name, len(ids), self.length))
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
            results, calls, tokens = {}, self.engine.leaf_calls, {}
            for name, ids, options in prepared:
                x = torch.zeros(1, self.length, dtype=torch.long)
                x[0, :len(ids)] = torch.tensor(ids)
                one = torch.zeros(1, self.length, dtype=torch.bfloat16)
                one[0, len(ids) - 1] = 1
                logits = self.engine.run(x, one)[0, :len(options)]
                probs = torch.softmax(logits, 0).tolist()
                best = max(range(len(options)), key=probs.__getitem__)
                results[name] = dict(answer=options[best][0], probabilities={k: p for (k, _), p in zip(options, probs)},
                                     prompt_tokens=len(ids))
                tokens[name] = len(ids)
            wall = perf_counter() - started
            self.last_evidence = dict(npu_calls=self.engine.leaf_calls - calls, questions=len(prepared),
                                      wall_seconds=wall, prompt_tokens=tokens, sequence_length=self.length)
            return dict(valid=True, results=results, seconds=wall, sequence_length=self.length,
                        host_work=list(HOST_WORK), execution_scope='all 24 layers and readout on NPU; tokenization and softmax on CPU')
