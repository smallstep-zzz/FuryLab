# SPDX-License-Identifier: Apache-2.0
"""Portable subset of the FuryNo5 coarse bundle preparation helpers (from the YOLO26 package support).

Derived from the FuryNo5 coarse bundle tools, 2026-11-26; size-1 stride tolerance as in FuryNo5 fix/refresh-size1-stride.
Copyright FuryNo5 contributors. Retain the accompanying Apache-2.0 notice.
The FakeTensor refresh is copied without changing its acceptance semantics.
"""
from hashlib import sha256
import importlib.metadata
from pathlib import Path
import sys

def digest(path):
    value = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()

def tensor_spec(value):
    return dict(shape=list(value.shape), stride=list(value.stride()), dtype=str(value.dtype),
                storage_offset=value.storage_offset(), requires_grad=value.requires_grad)

def sdk_identity(sdk, torch):
    root = Path(sdk.__file__).parent
    paths = {root/name for name in ('compiler/__init__.py', '_module/runnable.py', '_module/dfg.py',
                                   '_backend/torch_compile.py')}
    for name in ('export','_tensor','_utils'):
        paths.update((root/name).rglob('*.py'))
        if (root/(name+'.py')).is_file():
            paths.add(root/(name+'.py'))
    return dict(python=f'{sys.version_info.major}.{sys.version_info.minor}',
                torch_runtime=str(torch.__version__), torch_cuda=torch.version.cuda,
                packages={name:importlib.metadata.version(name) for name in ('torch', 'furiosa-torch', 'furiosa-tcc')},
                sdk_python={str(path.relative_to(root)):digest(path) for path in sorted(paths)})

def checked_path(root, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError('Bundle paths must be relative')
    path = root/relative
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Bundle path escapes its root')
    return path

def refresh_prepared_metadata(exported, input_metadata):
    """Recompute static FakeTensor offsets after export deserialization.

    This prototype changes metadata only. The saved input ABI anchors fake
    placeholder geometry; every existing tensor shape/stride/dtype/device/grad
    must survive. The exact recorded replay request remains the acceptance gate.
    No real tensor/model computation or fallback kernel is permitted.
    """
    import torch
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    nodes = list(exported.graph_module.graph.nodes)
    before = {node: dict(node.meta) for node in nodes}
    modes = set()

    def tensors(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, (tuple, list)):
            for item in value:
                yield from tensors(item)
        elif isinstance(value, dict):
            for item in value.values():
                yield from tensors(item)

    for node in nodes:
        for value in tensors(node.meta.get('val')):
            if isinstance(value, FakeTensor):
                modes.add(value.fake_mode)
    if len(modes) != 1:
        raise ValueError('Metadata refresh needs exactly one existing FakeTensorMode')
    mode = next(iter(modes))
    placeholders = [node for node in nodes if node.op == 'placeholder']
    specs = list(exported.graph_signature.input_specs)
    if len(placeholders) != len(specs):
        raise ValueError('Placeholder/signature arity differs')

    def frozen_spec(value):
        if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
                or value.layout != torch.strided or value.requires_grad):
            raise ValueError('Metadata refresh requires frozen CPU strided tensor bindings')
        result = tensor_spec(value)
        if (any(type(v) is not int or v <= 0 for v in result['shape'])
                or any(type(v) is not int or v < 0 for v in result['stride'])
                or type(result['storage_offset']) is not int or result['storage_offset'] < 0):
            raise ValueError('Metadata refresh requires positive static tensor geometry')
        return result

    def check_structure(old, new, path, changes, wrappers):
        if isinstance(old, torch.Tensor):
            if not isinstance(new, torch.Tensor):
                raise ValueError('Tensor metadata kind changed: ' + path)
            a, b = tensor_spec(old), tensor_spec(new)
            ao, bo = a.pop('storage_offset'), b.pop('storage_offset')
            # A size-1 axis never addresses memory; export and reload may disagree on its stride.
            inert = a['shape'] == b['shape'] and a['stride'] != b['stride'] and all(
                x == y or n == 1 for x, y, n in zip(a['stride'], b['stride'], a['shape'], strict=True))
            if inert:
                b['stride'] = a['stride']
            if (a != b or old.device != new.device or old.layout != new.layout
                    or old.is_conj() != new.is_conj() or old.is_neg() != new.is_neg()):
                raise ValueError('Metadata refresh changed non-offset tensor ABI: ' + path)
            if ao != bo:
                changes.append(dict(node=path, before=ao, after=bo))
            return old if inert else new
        elif isinstance(old, (tuple, list)):
            if not isinstance(new, (tuple, list)) or len(old) != len(new):
                raise ValueError('Metadata container changed: ' + path)
            if type(old) is not type(new):
                wrappers.append(dict(node=path, original=type(old).__name__,
                                     recomputed=type(new).__name__))
            checked = [check_structure(a, b, path + '[' + str(index) + ']', changes, wrappers)
                       for index, (a, b) in enumerate(zip(old, new, strict=True))]
            return type(old)(checked)
        elif isinstance(old, dict):
            if not isinstance(new, dict) or old.keys() != new.keys():
                raise ValueError('Metadata dictionary changed: ' + path)
            return {key: check_structure(old[key], new[key], path + '[' + repr(key) + ']', changes, wrappers)
                    for key in old}
        elif type(old) is not type(new) or old != new:
            raise ValueError('Non-tensor value metadata changed: ' + path)
        return new

    fake_arguments, expected_inputs = [], []
    user_index = 0
    old_fallback = mode.allow_fallback_kernels
    try:
        mode.allow_fallback_kernels = False
        with mode:
            for node, spec in zip(placeholders, specs, strict=True):
                old = node.meta.get('val')
                original = frozen_spec(old)
                if spec.kind.name == 'USER_INPUT':
                    if user_index >= len(input_metadata):
                        raise ValueError('Missing saved user input ABI')
                    expected = dict(input_metadata[user_index])
                    user_index += 1
                elif spec.kind.name in ('PARAMETER', 'BUFFER', 'CONSTANT_TENSOR'):
                    source = exported.state_dict if spec.target in exported.state_dict else exported.constants
                    expected = frozen_spec(source[spec.target])
                else:
                    raise ValueError('Unsupported non-Tensor input binding: ' + str(spec.kind))
                # The descriptor is authoritative only for a lost input offset.
                if {k: v for k, v in original.items() if k != 'storage_offset'} != {
                        k: v for k, v in expected.items() if k != 'storage_offset'}:
                    raise ValueError('Loaded placeholder differs from saved input ABI: ' + node.name)
                shape, stride, offset = expected['shape'], expected['stride'], expected['storage_offset']
                if (expected['requires_grad'] or any(type(v) is not int or v <= 0 for v in shape)
                        or any(type(v) is not int or v < 0 for v in stride)
                        or len(shape) != len(stride) or type(offset) is not int or offset < 0):
                    raise ValueError('Saved input ABI is not frozen static strided geometry')
                storage = offset + 1 + sum((size - 1) * step for size, step in zip(shape, stride, strict=True))
                base = torch.empty((storage,), dtype=old.dtype, device=old.device)
                argument = base.as_strided(shape, stride, offset)
                if tensor_spec(argument) != expected:
                    raise ValueError('Constructed FakeTensor differs from saved input ABI: ' + node.name)
                fake_arguments.append(argument)
                expected_inputs.append(expected)
            if user_index != len(input_metadata):
                raise ValueError('Unused saved user input ABI')
            # propagate_dont_convert_inputs preserves these explicit fake views.
            FakeTensorProp(exported.graph_module, mode=mode).propagate_dont_convert_inputs(*fake_arguments)
        changes, refreshed, wrappers = [], {}, []
        for node in nodes:
            if 'val' in before[node]:
                value = node.meta.get('val')
                refreshed[node] = check_structure(before[node]['val'], value, node.name, changes, wrappers)
        for node, expected in zip(placeholders, expected_inputs, strict=True):
            if tensor_spec(refreshed[node]) != expected:
                raise ValueError('Propagated placeholder differs from saved input ABI: ' + node.name)
        # Keep debug/provenance and all non-value metadata exactly as loaded.
        for node in nodes:
            node.meta.clear()
            node.meta.update(before[node])
            if node in refreshed:
                node.meta['val'] = refreshed[node]
        return dict(method='FakeTensorProp_static_input_ABI', offset_changes=changes,
                    container_representations_restored=wrappers,
                    tensor_input_count=len(fake_arguments), real_tensor_execution=False,
                    replay_key_relaxation=False)
    except BaseException:
        for node in nodes:
            node.meta.clear()
            node.meta.update(before[node])
        raise
    finally:
        mode.allow_fallback_kernels = old_fallback
