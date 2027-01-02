#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Cold, read-only host comparison. This code never starts the engine."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

BASE = 'c5f976dddd8a95e443c6fa1262bfb56312fc791ccb920f4545691b58191c969c'
ARM = 'd5b6b2f3808754feca21fb40aa0dc57030a6b501f46aa569d459b614764a8bb6'
CANONICAL = 'e036f983a73e4b892e2aea9791804e903fc99fa47e5bef047869091ccce9a137'
CODE = ('one-base', 'k-attn', 'k-en3', 'k-walk', 'k-en3-rt', 'k-exp', 'k-one')
PROMPT = ('prefill_gemm', 'prefill_expert', 'prefill_moe', 'prefill_attn', 'prefill_step',
          'prefill_relay', 'repack', 'prefill_rows128', 'prefill_dense', 'prefill_wide',
          'prefill_sites_v2', 'prefill_score', 'prefill_vals_same', 'prefill_small', 'pre_far')
REQUIRED = dict(VJ_VA_SLIDE='1', VJ_HY41_RMP='1', VJ_HY41_FAR_QUERY='1', VJ_HY41_DIRECT='4',
                VJ_HY41_LOAD='fast', VJ_CODE_VRAM='1', VJ_VRAM_KERNARG='1',
                HY41_TRACE_COMMITTED='2', HY41_RESET_FAR_PADDING='1')
ABSENT = ['VJ_HY41_FAR_ONE', 'VJ_HY41_EARLY_CHECK', 'ROOM_COUNT', 'HY41_BEST',
          'HY41_OVERLAY_BASE', 'LD_PRELOAD']


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native_command(engine, work, width, incoming, outgoing, arm):
    """Expected argv for Engine.start. Supply already checked FD names."""
    require(type(width) is int and width in (2, 4), 'private slot width')
    return list(map(str, [
        engine / 'hy41_flash', '--slot-width', width,
        '--model', work / 'Hy4.1-flash-IQ3_S-00001-of-00002.gguf',
        '--table', work / 'Hy4.1-flash-IQ3_S-00002-of-00002.gguf',
        '--table-copy', work / 'engram/layer1-prefix.bin',
        '--mod', engine / 'mod', '--prompt-mod', engine / 'pmod', '--prompt-way', 31,
        '--prompt-rows', 128, '--context', 262144, '--cache', 'q8', '--router-bf16',
        '--code-list', ','.join(str(engine / (name + '.txt')) for name in CODE),
        '--draft', work / 'dfly2.1/model-00132-of-00132.safetensors',
        '--draft-q8', work / 'dfly2.1/dfly2.1-q8_0.safetensors', '--spec-conf', '0.80',
        '--arm', arm, '--serve', f'{incoming}:{outgoing}', '--check-bounds']))


def inventory(engine, runtime):
    # Derive the order from the engine's load logic. The prefill opens
    # only the row-128, way-31 modules and does not reload decoder far.
    pin = {}
    for line in runtime.read_text().splitlines():
        digest, raw = line.split('  ', 1)
        if raw.endswith('.hsaco'):
            name = '/'.join(Path(raw).parts[-2:])
            require(name not in pin, 'duplicate module identity')
            pin[name] = digest
    decode = ['mod/vj_kfd_base.hsaco', 'mod/vj_hy41_step.hsaco']
    decode += sorted({p.relative_to(engine).as_posix() for p in (engine / 'mod').glob('*.hsaco')} - set(decode))
    prompt = [f'pmod/vj_hy41_{name}.hsaco' for name in PROMPT]
    require(len(decode) == 182 and len(prompt) == 15 and
            set(decode + prompt) | {'pmod/vj_hy41_far.hsaco'} == set(pin), 'unexpected package')
    actual = {f.relative_to(engine).as_posix() for d in ('mod', 'pmod')
              for f in (engine / d).rglob('*.hsaco')}
    require(actual == set(pin) and all(sha(engine / name) == digest for name, digest in pin.items()),
            'package differs from compiled inventory')
    data = ''.join(f'{pin[name]}  {name}\n' for name in decode * 3 + prompt * 3).encode()
    require(hashlib.sha256(data).hexdigest() == CANONICAL, 'unexpected load order')
    return data


def main(base, first, second, out):
    require(sha(base / 'live.sha256') == BASE, 'expected archived 6n package')
    require(not first.samefile(second), 'identical build directory')
    require(Path(os.environ['DEV_BULK']).resolve() / 'builds' / 'hy41' in out.resolve().parents
            and out.parent.name == 'serve', 'wrong evidence location')
    engine = base / 'build/engines/hy41'
    require(sha(engine / 'arm.txt') == ARM, 'unexpected arm')
    arm = (engine / 'arm.txt').read_text().strip()
    out.mkdir(mode=0o700)
    files = ('build/hy41_flash', 'native.patch', 'runtime.sha256', 'inputs.sha256', 'source.sha256',
             'guard.sha256', 'parent-source.sha256', 'candidate.sha256', 'verified.sha256')
    for stage in (first, second):
        for name in ('verified', 'inputs', 'runtime'):
            subprocess.run(['sha256sum', '--quiet', '-c', name + '.sha256'], cwd=stage, check=True)
        for name in ('source', 'guard', 'candidate'):
            subprocess.run(['sha256sum', '--quiet', '-c', '../' + name + '.sha256'],
                           cwd=stage / 'source', check=True)
    require(not (first / files[0]).samefile(second / files[0]), 'shared host')
    require(all((first / f).read_bytes() == (second / f).read_bytes() for f in files), 'rebuild drift')
    objects = sorted(f.name for f in (first / 'build/obj').glob('*.o'))
    require(len(objects) == 10 and all(sha(first / 'build/obj' / f) == sha(second / 'build/obj' / f)
                                       for f in objects), 'object drift')
    modules = inventory(engine, first / 'runtime.sha256')
    (out / 'expected_modules.sha256').write_bytes(modules)
    result = dict(offline=True, activated=False, hardware=False, certified=False, base=BASE, arm=ARM,
                  files={f: sha(first / f) for f in files},
                  objects={f: sha(first / 'build/obj' / f) for f in objects},
                  builds=[str(first), str(second)], expected_modules=CANONICAL,
                  per_rank=dict(decoder=182, reader=15), expected_registrations=modules.count(b'\n'),
                  argv_templates={str(w): native_command(Path('<engine>'), Path('<work>'), w,
                                                         '<input>', '<output>', arm) for w in (2, 4)},
                  required_environment=REQUIRED, absent_environment=ABSENT)
    (out / 'native.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print('PASS CPU host reproducibility and exact expected native image inventory', result['files'])


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
