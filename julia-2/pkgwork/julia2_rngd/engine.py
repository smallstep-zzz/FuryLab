# SPDX-License-Identifier: Apache-2.0
"""Julia-2 fixed-length SDK replay (56 resident NPU units); the caller owns the NPU lease."""
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import gc
import importlib
import json
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

from .bundle_support import checked_path, digest, refresh_prepared_metadata, sdk_identity, tensor_spec

SOURCE_WEIGHTS_SHA256 = 'c3ca206b91e7e490221ee85b098141e26f89ded2987510c82aeb84d6821994a2'
SCHEMA = 'julia2.coarse-runtime.v1'
READOUT = 255


def _json(path):
    if path.stat().st_size > 16 * 1024**2:
        raise ValueError('Oversized package metadata: ' + str(path))
    return json.loads(path.read_text())


def inspect_root(root, weights_dir=None):
    """Verify all packaged bytes and the stage graph on CPU only."""
    if weights_dir is not None:
        raise ValueError('This standalone release includes its fixed model state')
    root = Path(root).resolve()
    outer = _json(root / 'manifest.json')
    if outer.get('format') != 'FXB_EX' or outer.get('schema_version') != 1 or outer.get('standalone') is not True:
        raise ValueError('Expected a standalone FXB_EX schema1 package')
    files = outer['files']
    for name, receipt in files.items():
        path = checked_path(root, name)
        if path.stat().st_size != receipt['size'] or digest(path) != receipt['sha256']:
            raise ValueError('Portable payload checksum differs: ' + name)

    def payload(name):
        if name not in files:
            raise ValueError('Payload omitted from package integrity map: ' + str(name))
        return checked_path(root, name)

    config = _json(payload('runtime_config.json'))
    if config.get('schema') != SCHEMA or config.get('source_weights_sha256') != SOURCE_WEIGHTS_SHA256:
        raise ValueError('Unsupported Julia-2 runtime contract')
    length = config['sequence_length']
    if type(length) is not int or length <= 0 or length % 64:
        raise ValueError('Invalid fixed sequence length')
    directory = config['stage']
    stage_root = checked_path(root, directory)
    manifest = _json(payload(directory + '/stage.json'))
    if manifest.get('schema') != 'coarse-stage-bundle.v1':
        raise ValueError('Unknown stage bundle schema')
    required = {manifest['dispatch'], manifest['fixed']}
    for descriptor in manifest['units'].values():
        required.update((descriptor['prepared'], descriptor['capture'] + '/execution_plan.json'))
        plan = _json(payload(directory + '/' + descriptor['capture'] + '/execution_plan.json'))
        if plan.get('format') != 'sdk-runnable' or plan.get('version') != 1 or len(plan['steps']) != 1:
            raise ValueError('Each leaf needs exactly one public SDK Runnable request')
        for step in plan['steps']:
            relative = descriptor['capture'] + '/' + step['path']
            required.add(relative)
            if digest(checked_path(stage_root, relative)) != step['sha256']:
                raise ValueError('Runnable checksum differs')
    if not required <= manifest['files'].keys():
        raise ValueError('Stage omitted a referenced payload hash')
    for name, checksum in manifest['files'].items():
        if digest(payload(directory + '/' + name)) != checksum:
            raise ValueError('Stage payload checksum differs: ' + name)
    if sha256(json.dumps(manifest['fixed_metadata'], sort_keys=True).encode()).hexdigest() != manifest['fixed_metadata_sha256']:
        raise ValueError('Fixed tensor metadata hash differs')
    if len(manifest['units']) != config['expected_units']:
        raise ValueError('Unexpected unit count')
    ins, outs = manifest['ports']['inputs'], manifest['ports']['outputs']
    if (len(ins) != 2 or ins[0]['spec']['shape'] != [1, length] or ins[0]['spec']['dtype'] != 'torch.int64'
            or ins[1]['spec']['shape'] != [1, length] or ins[1]['spec']['dtype'] != 'torch.bfloat16'
            or len(outs) != 1 or outs[0]['spec']['shape'] != [1, READOUT]):
        raise ValueError('Unexpected fixed NN input/output contract')
    for name in ('tokenizer.json', 'tokenizer_config.json'):
        payload(config['tokenizer'] + '/' + name)
    return dict(config=config, root=stage_root, manifest=manifest,
                dispatch=_json(checked_path(stage_root, manifest['dispatch'])),
                tokenizer=checked_path(root, config['tokenizer']), length=length)


class Engine:
    def __init__(self, root, stack, inspected=None):
        self.modules, self.fixed, self.replay_stats = {}, {}, []
        self.torch = self.sdk = self.device = None
        self.metadata_refresh = {}
        self.closed = False
        self.device_started = False
        self.leaf_calls = 0
        self.info = inspected if inspected is not None else inspect_root(root)
        stack.callback(self.close)
        try:
            self._load()
        except BaseException:
            self.close()
            raise

    @contextmanager
    def forbid_compilation(self):
        def forbidden(*unused, **unused_keywords):
            raise RuntimeError('Compilation forbidden in packaged Julia-2 inference')
        native = importlib.import_module('furiosa.torch._C')
        with ExitStack() as guards:
            guards.enter_context(patch.object(self.sdk.compiler, 'compile', forbidden))
            for name in ('compile', 'compile_raw_dfg'):
                if hasattr(native.compiler, name):
                    guards.enter_context(patch.object(native.compiler, name, forbidden))
            yield

    def _flat(self, value):
        values = (value,) if isinstance(value, self.torch.Tensor) else value
        if not isinstance(values, (tuple, list)) or not values or not all(isinstance(t, self.torch.Tensor) for t in values):
            raise ValueError('Expected Tensor or nonempty flat Tensor tuple/list')
        return tuple(values)

    def _load(self):
        import torch
        import furiosa.torch as sdk
        from safetensors.torch import load_file
        from fxbex.replay import replay
        self.torch, self.sdk, self.device = torch, sdk, torch.device('furiosa:0')
        torch.set_num_threads(2)
        sdk.config.set_cpu_fallback(False)
        sdk.set_fusion(8)
        sdk.set_mesh_kind(sdk.MeshKind.Single())
        manifest, root = self.info['manifest'], self.info['root']
        if manifest['sdk'] != sdk_identity(sdk, torch):
            raise ValueError('Exact recorded SDK runtime/source identity differs')
        policy = manifest['compiler_policy']
        module = exported = states = value = None
        try:
            with torch.no_grad(), self.forbid_compilation():
                config = sdk.config.CompilerConfig(implicit_type_casting=policy['implicit_type_casting'],
                                                   implicit_type_casting_all_activation=False)
                for name, descriptor in manifest['units'].items():
                    exported = torch.export.load(checked_path(root, descriptor['prepared']))
                    self.metadata_refresh[name] = refresh_prepared_metadata(exported, descriptor['input_metadata'])
                    with replay(checked_path(root, descriptor['capture']), guard_native=True) as stats:
                        module = sdk.CompileModule.from_exported(exported, compiler_config=config)
                    if stats.replay_hits != 1 or stats.compile_calls != 0:
                        raise ValueError('Expected one exact replay hit and zero compilations: ' + name)
                    self.modules[name] = module
                    self.replay_stats.append(stats)
                    module = exported = None
                states = load_file(str(checked_path(root, manifest['fixed'])), device='cpu')
                if set(states) != set(manifest['fixed_metadata']):
                    raise ValueError('Fixed root tensor bindings differ')
                for name, value in states.items():
                    if tensor_spec(value) != manifest['fixed_metadata'][name]:
                        raise ValueError('Fixed root tensor ABI differs: ' + name)
                self.fixed = states
                states = value = None
                self.after_load = [(s.compile_calls, s.replay_hits) for s in self.replay_stats]
                with self.forbid_compilation():
                    for module in self.modules.values():
                        self.device_started = True
                        module.to(self.device)
                    module = None
                    self.fixed = {name: value.to(self.device) for name, value in self.fixed.items()}
        finally:
            module = exported = states = value = None
            if sys.exc_info()[2] is not None:
                traceback.clear_frames(sys.exc_info()[2])

    def _decode(self, argument, environment):
        if not isinstance(argument, dict) or len(argument) != 1:
            raise ValueError('Invalid dispatch argument')
        if 'ref' in argument:
            return environment[argument['ref']]
        for kind, factory in (('tuple', tuple), ('list', list)):
            if kind in argument:
                return factory(self._decode(item, environment) for item in argument[kind])
        raise ValueError('Unknown dispatch argument')

    def _dispatch(self, inputs, counts):
        graph = self.info['dispatch']
        if graph.get('schema') != 'coarse-dispatch.v1' or len(inputs) != graph['input_count']:
            raise ValueError('Dispatch/input arity differs')
        environment = {}
        for instruction in graph['instructions']:
            name, op = instruction['name'], instruction['op']
            if name in environment:
                raise ValueError('Duplicate dispatch node')
            if op == 'placeholder':
                environment[name] = inputs[instruction['index']]
            elif op == 'get_attr':
                environment[name] = self.fixed[instruction['key']]
            elif op == 'call_module':
                key = instruction['target']
                arguments = self._decode(instruction['args'], environment)
                if (key not in self.modules or not isinstance(arguments, tuple)
                        or not all(isinstance(t, self.torch.Tensor) and t.device.type == self.device.type for t in arguments)):
                    raise ValueError('Leaf requires flat resident NPU tensor arguments')
                counts[key] += 1
                self.leaf_calls += 1
                value = self.modules[key](*arguments)
                self._flat(value)
                environment[name] = value
            elif op == 'getitem':
                container = self._decode(instruction['container'], environment)
                if not isinstance(container, (tuple, list)) or type(instruction['index']) is not int:
                    raise ValueError('Dispatch may extract tuple/list values only')
                environment[name] = container[instruction['index']]
            elif op == 'output':
                return self._flat(self._decode(instruction['value'], environment))
            else:
                raise ValueError('Uncompiled root model operation: ' + str(op))
        raise ValueError('Dispatch has no output')

    def run(self, ids, onehot):
        """Fresh H2D -> all resident NPU leaves -> CPU readout logits [1,255] float32."""
        if self.closed:
            raise RuntimeError('Julia-2 engine is closed')
        torch, sdk, length = self.torch, self.sdk, self.info['length']
        if (ids.dtype != torch.int64 or list(ids.shape) != [1, length] or onehot.dtype != torch.bfloat16
                or list(onehot.shape) != [1, length] or ids.device.type != 'cpu' or onehot.device.type != 'cpu'):
            raise ValueError('Expected CPU int64 ids and bfloat16 one-hot of shape [1,%d]' % length)
        if sdk.config.get_cpu_fallback():
            raise RuntimeError('SDK CPU fallback must remain disabled')
        outputs = value = None
        try:
            with torch.no_grad(), self.forbid_compilation():
                counts = {key: 0 for key in self.modules}
                outputs = self._dispatch((ids.to(self.device), onehot.to(self.device)), counts)
                if any(count != 1 for count in counts.values()):
                    raise ValueError('Each leaf must execute exactly once')
                value, = outputs
                logits = value.cpu().float()
                sdk.current_stream(self.device).synchronize()
                if (list(logits.shape) != [1, READOUT] or not bool(torch.isfinite(logits).all())
                        or sdk.config.get_cpu_fallback()
                        or [(s.compile_calls, s.replay_hits) for s in self.replay_stats] != self.after_load):
                    raise RuntimeError('Invalid logits or compiler/replay/fallback state changed')
                return logits
        finally:
            outputs = value = None
            if sys.exc_info()[2] is not None:
                traceback.clear_frames(sys.exc_info()[2])

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.modules.clear()
        self.fixed = {}
        if sys.exc_info()[2] is not None:
            traceback.clear_frames(sys.exc_info()[2])
        gc.collect()
        if self.device_started and self.sdk is not None and self.device is not None:
            self.sdk.current_stream(self.device).synchronize()
