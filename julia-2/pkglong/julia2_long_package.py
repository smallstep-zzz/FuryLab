"""Julia-2 긴 텍스트판 패키지 조립(capture 결과 위에). 128토큰 판 산출물은 건드리지 않는다. 출력 부모는 새 폴더여야 한다."""
import json, shutil, sys
from hashlib import sha256
from pathlib import Path

ROOT = Path('/work/julia2')
SRC = Path('/work/julia2/pkglong/build/source')
OUT = Path('/work/julia2/pkglong/out/julia2-bf16-long32k.fxbx')
SOURCE_WEIGHTS_SHA256 = 'c3ca206b91e7e490221ee85b098141e26f89ded2987510c82aeb84d6821994a2'
REVISION = 'b3e610b47d140cc4fcbd00d7b58b86184a13bcff'
VERSION = '0.10.9'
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


def main():
    from tplmachine.fxb_export.package import build
    from fxbex.package import inspect
    from importlib.metadata import version
    if OUT.exists() or OUT.parent.exists():
        raise FileExistsError('Use a fresh output parent')
    if digest(ROOT / 'src/model.safetensors') != SOURCE_WEIGHTS_SHA256:
        raise ValueError('Original checkpoint differs from the reviewed revision')
    if not (SRC / 'execution_plan.json').is_file():
        raise ValueError('capture has not produced execution_plan.json')
    OUT.parent.mkdir(parents=True)
    work = OUT.parent / 'source'
    shutil.copytree(SRC, work, ignore=shutil.ignore_patterns('__pycache__'))
    for d in ['licenses', 'assets', 'rebuild']:
        (work / d).mkdir()
    src = ROOT / 'src'
    for name in ['LICENSE', 'NOTICE']:
        shutil.copyfile(src / name, work / 'licenses' / (name + '.julia2'))
    shutil.copyfile(src / 'licenses/TRUNK-LICENSE-apache-2.0.txt', work / 'licenses/TRUNK-LICENSE-apache-2.0.txt')
    shutil.copyfile('/work/furyno5/LICENSE', work / 'licenses/FuryNo5-Apache-2.0.txt')
    (work / 'licenses/NOTICE.txt').write_text(
        'Julia-2 trunk weights and runtime prompt: SupersonicLabs/Julia-2, Apache-2.0 (checkpoint status DRAFT in the model card).\n'
        'This package contains the text/JSON decision path only. The audio tower, vision tower and live sessions are not included.\n'
        'Bundled Python: the Furiosa-Hug-Anything compiler_engine sources (pinned by SHA256; no LICENSE file was found in the copy used) and the Julia-2 long-prompt adapter.\n'
        'No Furiosa SDK or driver binaries are redistributed.\n')
    for name in ['chunk_runtime.py', 'microchunk.py', 'DESIGN.md', 'FHA_PROPOSAL.md']:
        shutil.copyfile(ROOT / 'chunk' / name, work / 'rebuild' / name)
    (work / 'rebuild/README.md').write_text('# Rebuild notes\n\nchunk_runtime.py is the 64-token chunk prefill (qwen35-family, Julia-2 verified); microchunk.py is its CPU reference; DESIGN.md/FHA_PROPOSAL.md describe the design and measurements. Source checkpoint SupersonicLabs/Julia-2 revision %s.\n' % REVISION)
    origin = dict(source_url='https://huggingface.co/SupersonicLabs/Julia-2', revision=REVISION,
                  weights_sha256=SOURCE_WEIGHTS_SHA256, license='Apache-2.0', checkpoint_status='DRAFT')
    save(work / 'assets/original-source.json', origin)
    save(work / 'assets/example.json', EXAMPLE)
    py = work / 'python'
    sources = {str(p.relative_to(py)): digest(p) for pkg in ('compiler_engine', 'julia2_rngd_long') for p in sorted((py / pkg).glob('*.py'))}
    wdigest = digest(work / 'weights/model.safetensors')
    packages = {n: version(n) for n in ['torch', 'numpy', 'safetensors', 'tokenizers', 'transformers', 'furiosa-torch', 'furiosa-tcc']}
    io = dict(schema_version=1, method='predict',
              inputs={'state': {'type': 'string|object|array', 'description': 'situation to decide on, text or JSON (up to 32768 prompt tokens)'},
                      'questions': {'type': 'object', 'description': 'name -> {type: choice|score|noul, instructions, criteria}; 1..8 entries'}},
              outputs={'valid': {'type': 'boolean'},
                       'results': {'type': 'object', 'description': 'per question: answer, probabilities per option, prompt_tokens'}},
              example_input=EXAMPLE,
              expected_result='A probability for every option and the most likely option for each question; nothing is generated. '
                              'Prompts longer than 32768 tokens are rejected, not truncated.')
    save(work / 'manifest.json', dict(
        model={'name': 'Julia-2', 'modality': 'decision', 'cli_identifier': 'Julia-2', 'revision': REVISION},
        release_version='long32k-0.1', compatibility={'hardware': 'rngd', 'fusion': 8, 'packages': packages},
        runtime={'adapter': 'julia2_long_replay', 'version': VERSION,
                 'bundled_python': {'root': 'python', 'packages': ['julia2_rngd_long', 'compiler_engine'],
                                    'entrypoint': 'julia2_rngd_long.adapter:Adapter'}},
        context={'max_tokens': 32768, 'page_size': 512, 'chunk_tokens': 64, 'full_length_validated': False,
                 'validated_up_to_tokens': 32769, 'unvalidated': '32769..262144 pending'},
        io_contract=io, host_work=['prompt rendering and tokenization', 'softmax over option codes'],
        delivery={'minimum_fxbx': VERSION, 'includes': ['recorded SDK runnables', 'weights', 'tokenizer', 'Python adapter and runtime'],
                  'requires_host': ['RNGD driver', 'matching Furiosa SDK and Python dependencies'],
                  'trust': 'Contains executable Python; use trusted publishers only'}))
    save(work / 'runtime_config.json', dict(
        schema='julia2.long-runtime.v1', source_weights_sha256=SOURCE_WEIGHTS_SHA256, packaged_weights_sha256=wdigest,
        max_tokens=32768, page_size=512, chunk_tokens=64, readout_dtype='bfloat16', project_sources=sources,
        compiler_policy='recorded-runnables-only'))
    save(work / 'weights_index.json', {'weights': [{'path': 'weights/model.safetensors', 'sha256': wdigest},
                                                   {'path': 'weights/config.json'}]})
    save(work / 'memory_plan.json', dict(schema_version=1, kind='adapter-logical-memory-v1',
                                         weight_logical_bytes=2 * (work / 'weights/model.safetensors').stat().st_size, states=[], policy={}))
    result = build(work, OUT, standalone=True, source_url=origin['source_url'], source_revision=REVISION)
    m = inspect(result)
    receipt = dict(state='packaged_independent_execution_pending', package=str(result), sha256=digest(result),
                   bytes=Path(result).stat().st_size, adapter=m['runtime']['adapter'], source=origin, runnables=len(json.loads((work / 'execution_plan.json').read_text())['steps']))
    save(OUT.parent / 'assembly.json', receipt)
    print(json.dumps(receipt, indent=1))


main()
