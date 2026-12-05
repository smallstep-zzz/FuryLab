"""Assemble the Julia-2 (text path, T=128) coarse bundle into a standalone FXBX package with FuryNo5's producer.

PYTHONPATH must contain FuryNo5 (tplmachine) and the SDK Python's fxbex. Output parent must be new.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from math import prod
from pathlib import Path
import shutil

SOURCE_WEIGHTS_SHA256 = 'c3ca206b91e7e490221ee85b098141e26f89ded2987510c82aeb84d6821994a2'
EXAMPLE = dict(state={'ticket': 'I was charged twice for my subscription and want a refund.'},
               questions={'team': dict(type='choice', instructions='Which team should handle this ticket?',
                                       criteria={'billing': 'Payments: charges, refunds, invoices',
                                                 'tech': 'Technical support: login, app errors'})})


def digest(path):
    h = sha256()
    with Path(path).open('rb') as s:
        for c in iter(lambda: s.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def assemble(bundle, source, adapter_dir, work, validation, producer, output, *, revision, version_tag, length):
    from tplmachine.fxb_export.package import build
    from fxbex.package import inspect
    bundle, source, work, output = Path(bundle), Path(source), Path(work), Path(output)
    if digest(source / 'model.safetensors') != SOURCE_WEIGHTS_SHA256:
        raise ValueError('Original checkpoint differs from the reviewed revision')
    if output.exists() or output.parent.exists():
        raise FileExistsError('Use a fresh output parent for every candidate')
    output.parent.mkdir(parents=True)
    root = output.parent / 'source'
    for d in ['components/stage', 'tokenizer', 'assets', 'licenses', 'rebuild', 'python']:
        (root / d).mkdir(parents=True)
    manifest = json.loads((bundle / 'stage.json').read_text())
    if len(manifest['units']) < 1:
        raise ValueError('Empty bundle')
    dest = root / 'components/stage'
    for relative in [*manifest['files'], 'stage.json']:
        path = bundle / relative
        if path.is_symlink() or not path.resolve().is_relative_to(bundle.resolve()):
            raise ValueError('Unsafe stage payload')
        if relative != 'stage.json' and digest(path) != manifest['files'][relative]:
            raise ValueError('Stage content changed')
        t = dest / relative
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, t)
    weight_bytes = sum(prod(s['shape']) * {'torch.bfloat16': 2, 'torch.float32': 4, 'torch.int64': 8}.get(s['dtype'], 4)
                       for s in manifest['fixed_metadata'].values())
    for name in ['tokenizer.json', 'tokenizer_config.json', 'merges.txt', 'vocab.json']:
        shutil.copyfile(source / 'tokenizer' / name, root / 'tokenizer' / name)
    shutil.copytree(adapter_dir, root / 'python/julia2_rngd', ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['LICENSE', 'NOTICE']:
        shutil.copyfile(source / name, root / 'licenses' / (name + '.julia2'))
    shutil.copyfile(source / 'licenses/TRUNK-LICENSE-apache-2.0.txt', root / 'licenses/TRUNK-LICENSE-apache-2.0.txt')
    shutil.copyfile(Path(producer) / 'LICENSE', root / 'licenses/FuryNo5-Apache-2.0.txt')
    (root / 'licenses/NOTICE.txt').write_text(
        'Julia-2 trunk weights and runtime prompt: SupersonicLabs/Julia-2, Apache-2.0 (checkpoint status DRAFT in the model card).\n'
        'This package contains the text/JSON decision path only. The audio tower (EmbeddingGemma-2, Apache-2.0), vision tower and live sessions are not included.\n'
        'Adapter and copied FuryNo5 helpers: Apache-2.0. No Furiosa SDK or driver binaries are redistributed.\n')
    for name in ['julia2_npu.py', 'build.py', 'run_npu_fix.py']:
        if (work / name).exists():
            shutil.copyfile(work / name, root / 'rebuild' / name)
    shutil.copyfile(validation, root / 'assets/prepackage-validation.json')
    (root / 'rebuild/README.md').write_text(
        '# 재현 자료\n\n`julia2_npu.py`는 원본 Julia-2 trunk를 고정 길이(T=%d) 무상태 정방향으로 다시 쓴 모델이고, '
        '`build.py`는 FuryNo5 `build_whole`로 컴파일한 호출입니다. 원본 체크포인트는 SupersonicLabs/Julia-2 리비전 %s 입니다. '
        '실행에는 원본 다운로드나 컴파일이 필요하지 않습니다.\n' % (length, revision))
    origin = dict(source_url='https://huggingface.co/SupersonicLabs/Julia-2', revision=revision,
                  weights_sha256=SOURCE_WEIGHTS_SHA256, license='Apache-2.0', checkpoint_status='DRAFT')
    save(root / 'assets/original-source.json', origin)
    save(root / 'assets/example.json', EXAMPLE)
    packages = {n: version(n) for n in ['torch', 'numpy', 'safetensors', 'tokenizers', 'furiosa-torch', 'furiosa-tcc']}
    io = dict(schema_version=1, method='predict',
              inputs={'state': {'type': 'string|object|array', 'description': 'situation to decide on, text or JSON'},
                      'questions': {'type': 'object', 'description': 'name -> {type: choice|score|noul, instructions, criteria}; 1..8 entries'}},
              outputs={'valid': {'type': 'boolean'},
                       'results': {'type': 'object', 'description': 'per question: answer, probabilities per option, prompt_tokens'}},
              example_input=EXAMPLE,
              expected_result='A probability for every option and the most likely option for each question; nothing is generated. '
                              'Prompts longer than %d tokens are rejected, not truncated.' % length)
    save(root / 'manifest.json', dict(
        model={'name': 'Julia-2', 'modality': 'decision', 'cli_identifier': 'Julia-2'},
        release_version=version_tag, compatibility={'hardware': 'rngd', 'fusion': 8, 'packages': packages},
        runtime={'adapter': 'julia2_coarse_replay', 'version': version('fxbx'),
                 'bundled_python': {'root': 'python', 'packages': ['julia2_rngd'], 'entrypoint': 'julia2_rngd.adapter:Adapter'}},
        weights={'mode': 'packaged_fixed_state'}, io_contract=io,
        host_work=['prompt rendering and tokenization', 'softmax over option codes']))
    save(root / 'runtime_config.json', dict(
        schema='julia2.coarse-runtime.v1', source_weights_sha256=SOURCE_WEIGHTS_SHA256, stage='components/stage',
        expected_units=len(manifest['units']), sequence_length=length, tokenizer='tokenizer',
        assets={'example': 'assets/example.json'}))
    save(root / 'execution_plan.json', dict(format='bundled-static-execution-fxb', artifacts=['components/stage'],
                                            outer_npu_calls=len(manifest['units'])))
    save(root / 'weights_index.json', {'weights': [{'path': 'components/stage/' + manifest['fixed']}]})
    save(root / 'memory_plan.json', dict(schema_version=1, kind='adapter-logical-memory-v1',
                                         weight_logical_bytes=weight_bytes, states=[], policy={}))
    result = build(root, output, standalone=True, source_url=origin['source_url'], source_revision=revision)
    m = inspect(result)
    if m['runtime']['adapter'] != 'julia2_coarse_replay' or not m['standalone']:
        raise ValueError('Unexpected producer package result')
    receipt = dict(state='packaged_independent_execution_pending', package=str(result), sha256=digest(result),
                   bytes=result.stat().st_size, source=origin, units=len(manifest['units']))
    save(output.parent / 'assembly.json', receipt)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ['bundle', 'source', 'adapter-dir', 'work', 'validation', 'producer', 'output']:
        p.add_argument('--' + n, type=Path, required=True)
    p.add_argument('--source-revision', required=True)
    p.add_argument('--version', required=True)
    p.add_argument('--length', type=int, default=128)
    a = p.parse_args()
    print(json.dumps(assemble(a.bundle, a.source, a.adapter_dir, a.work, a.validation, a.producer, a.output,
                              revision=a.source_revision, version_tag=a.version, length=a.length)))


if __name__ == '__main__':
    main()
