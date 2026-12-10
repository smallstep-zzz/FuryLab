"""Unlimited-SVG on Furiosa RNGD: image -> SVG text with four compiled runnable DAGs chained on one chip.

SAM (8 units) -> CLIP+projector (1 unit) -> LM prefill (12 units, 512 prompt rows) -> greedy decode (6 units,
KV cache 32768 kept on the device). The host does image padding/normalization, tokenization, embedding lookup,
image-row scatter, rotary rows, masks and argmax. No original model code or compiler is used at run time.
Weights are not bundled: the original baidu/Unlimited-SVG checkpoint is downloaded (SHA-256 checked) and its tensors,
stacked/concatenated as host/weights_source.json says, are placed on the device once and fed to every unit.
"""
import json
import math
import re
import tempfile
import time
from uuid import uuid4
from pathlib import Path
from xml.etree import ElementTree

PROMPT = "<image> SVG:"
IMAGE_TOKEN = 128815
SIZE = 1024
T = 512          # compiled prompt rows
LMAX = 32768     # compiled KV length


class Adapter:
    @staticmethod
    def preflight(root, weights_dir=None):
        if weights_dir is not None:
            raise ValueError('Weights come from the original checkpoint named in host/weights_source.json')
        for part in ('sam', 'clip', 'prefill', 'decode'):
            if not (root / 'dags' / part / 'execution_plan.json').is_file():
                raise ValueError('Missing compiled unit: ' + part)
        if not all((root / 'host' / f).is_file() for f in ('host.safetensors', 'tokenizer.json', 'weights_source.json')):
            raise ValueError('Missing host tables or tokenizer')

    def __init__(self, root, report, stack, weights_dir=None):
        import torch
        from safetensors.torch import load_file
        from tokenizers import Tokenizer
        from fxbex.runtime import RunnableDAG
        self.torch = torch
        self.report = Path(report) if report is not None else None
        self.tok = Tokenizer.from_file(str(root / 'host/tokenizer.json'))
        self.config = json.loads((root / 'host/config.json').read_text())
        host = load_file(str(root / 'host/host.safetensors'))
        self.cos, self.sin = host['cos'], host['sin']
        started = time.perf_counter()
        ext = self.original_weights(json.loads((root / 'host/weights_source.json').read_text()))
        self.emb = ext.pop('host/model.embed_tokens.weight')
        self.newline, self.separator = ext.pop('host/model.image_newline'), ext.pop('host/model.view_seperator')
        self.dags = {part: RunnableDAG(root / 'dags' / part) for part in ('sam', 'clip', 'prefill', 'decode')}
        # each unit takes its original weights as inputs; prefill and decode share one device copy
        self.ext = {part: {n: ext[n] for n in dag.config['inputs'] if n.startswith('ck/')} for part, dag in self.dags.items()}
        self.load_seconds = time.perf_counter() - started

    def original_weights(self, source):
        from safetensors import safe_open
        from fxbex.hub import original_checkpoint
        path = original_checkpoint(source['checkpoint'])
        torch = self.torch

        def build(recipe, f):
            if isinstance(recipe, str):
                return f.get_tensor(recipe)
            if 'reshape' in recipe:
                return build(recipe['reshape'], f).reshape(recipe['to'])
            (op, parts), = recipe.items()
            return (torch.stack if op == 'stack' else torch.cat)([build(r, f) for r in parts])
        out = {}
        with safe_open(str(path), 'pt') as f:
            for name, recipe in source['tensors'].items():
                t = build(recipe, f).contiguous()
                out[name] = t.to('furiosa:0') if name.startswith('ck/') else t
        return out

    def close(self):
        for dag in getattr(self, 'dags', {}).values():
            dag.close()
        self.dags = {}

    def validate_predict_inputs(self, inputs):
        if not isinstance(inputs, dict) or set(inputs) - {'image', 'max_new_tokens'}:
            raise ValueError('Expected image and optional max_new_tokens')
        image = inputs.get('image')
        if not isinstance(image, str) or not Path(image).is_file():
            raise ValueError('image must name an existing image on this server')
        limit = LMAX - self.prompt_length()
        max_new = inputs.get('max_new_tokens', limit)
        if type(max_new) is not int or not 1 <= max_new <= limit:
            raise ValueError(f'max_new_tokens must be an integer from 1 to {limit}')
        return dict(image=image, max_new_tokens=max_new)

    def prompt_ids(self):
        before, after = PROMPT.split('<image>')
        q = math.ceil((SIZE // 16) / 4)
        image_ids = ([IMAGE_TOKEN] * q + [IMAGE_TOKEN]) * q + [IMAGE_TOKEN]
        head = [self.config['bos_token_id']] + self.tok.encode(before, add_special_tokens=False).ids
        return head, image_ids, self.tok.encode(after, add_special_tokens=False).ids

    def prompt_length(self):
        return sum(map(len, self.prompt_ids()))

    def pixels(self, path):
        import numpy as np
        from PIL import Image, ImageOps
        with Image.open(path) as img:
            view = ImageOps.pad(ImageOps.exif_transpose(img).convert('RGB'), (SIZE, SIZE), color=(127, 127, 127))
        x = self.torch.from_numpy(np.asarray(view, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return ((x - 0.5) / 0.5)[None].to(self.torch.bfloat16).contiguous()

    def predict(self, inputs):
        torch, bf = self.torch, self.torch.bfloat16
        inputs = self.validate_predict_inputs(inputs)
        head, image_ids, tail = self.prompt_ids()
        ids = head + image_ids + tail
        n, eos = len(ids), self.config['eos_token_id']
        t0 = time.perf_counter()
        with torch.no_grad():
            f1 = self.dags['sam'].predict_tensors({'in0': self.pixels(inputs['image']), **self.ext['sam']}, output_device='furiosa')['outputs']
            feats = self.dags['clip'].predict_tensors({'in0': next(iter(f1.values())), **self.ext['clip']})['outputs']
            feats = next(iter(feats.values()))[0]                                   # [256, H]
            h = int(feats.shape[0] ** 0.5)
            grid = torch.cat([feats.view(h, h, -1), self.newline.expand(h, 1, -1).to(bf)], 1).view(-1, feats.shape[-1])
            rows = torch.cat([grid, self.separator[None].to(bf)], 0)
            x = torch.zeros(T, self.emb.shape[1], dtype=bf)
            x[:n] = self.emb[torch.tensor(ids)].to(bf)
            x[len(head):len(head) + len(image_ids)] = rows
            i = torch.arange(T)
            mask = torch.where(i[None, :] <= i[:, None], 0.0, float('-inf')).to(bf)
            last = torch.zeros(1, T, dtype=bf)
            last[0, n - 1] = 1
            t1 = time.perf_counter()
            pre = self.dags['prefill']
            out = pre.predict_tensors({'in0': x, 'in1': self.cos[:T], 'in2': self.sin[:T], 'in3': mask, 'in4': last, **self.ext['prefill']},
                                      output_device='cpu')['outputs']
            logits, *kv = [out[name] for name in pre.config['outputs']]
            heads, _, dim = kv[0].shape
            caches = []
            for c in kv:                                            # pad prompt k/v into the compiled KV length
                z = torch.zeros(heads, LMAX, dim, dtype=bf)
                z[:, :c.shape[1]] = c
                caches.append(z.to('furiosa:0'))
            del kv, out
            tokens = [int(logits.float().argmax())]
            t2 = time.perf_counter()
            dec = self.dags['decode']
            names = dec.config['outputs']
            while len(tokens) < inputs['max_new_tokens'] and tokens[-1] != eos:
                pos = n + len(tokens) - 1
                step_mask = torch.full((1, LMAX), float('-inf'))
                step_mask[0, :pos + 1] = 0
                feed = {'in0': self.emb[tokens[-1]][None].to(bf), 'in1': self.cos[pos:pos + 1], 'in2': self.sin[pos:pos + 1],
                        'in3': step_mask.to(bf), 'in4': torch.tensor([pos])}
                feed.update({f'in{5 + j}': c for j, c in enumerate(caches)}, **self.ext['decode'])
                out = dec.predict_tensors(feed, output_device='furiosa')['outputs']
                caches = [out[name] for name in names[1:]]
                tokens.append(int(out[names[0]].cpu().float().argmax()))
                del out
            del caches
            t3 = time.perf_counter()
        text = self.tok.decode([t for t in tokens if t != eos], skip_special_tokens=False)
        match = re.search(r'<svg\b.*?</svg>', text, re.DOTALL)
        svg, valid = (match.group(0) if match else text), False
        if match:
            try:
                ElementTree.fromstring(svg)
                valid = True
            except ElementTree.ParseError:
                pass
        steps = max(1, len(tokens) - 1)
        extra = {}
        if valid:  # a file the serving page can show as an image (and offer for download)
            out = Path(self.report or tempfile.gettempdir()) / 'images' / f'{uuid4().hex}.svg'
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(svg, encoding='utf-8')
            extra['image_path'] = str(out.resolve())
        return dict(svg=svg, **extra, complete=bool(match), valid_xml=valid, tokens=len(tokens), finished=tokens[-1] == eos,
                    timing_ms=dict(vision=round(1000 * (t1 - t0), 1), prefill=round(1000 * (t2 - t1), 1),
                                   decode=round(1000 * (t3 - t2), 1), per_token=round(1000 * (t3 - t2) / steps, 2)),
                    precision='BF16')
