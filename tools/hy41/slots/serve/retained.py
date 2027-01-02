#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Cold verification of this campaign's private native CPU evidence."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import ledger
import test_archives
import test_exits

ROOT = Path('/srv/dev-bulk/builds/hy41/cert-1229-1229')
HERE = Path(__file__).resolve().parent
BASE = ROOT/'slots/serve'
SOURCE = Path('/srv/dev/projects/vj-hy41-cert-1229/tools/hy41/slots/serve')
KNOWN = {
    'proof-v1/evidence.sha256': '88e64a5b85cc9804c318b5443725a300ec773ce8f2ac0882a28a7bcaa2890639',
    'identity-tag-v1/native.json': '2fe126d743d5a79ecf62afe6c3dc8acb24e4a8744153864cccb5375de2da27fd',
    'tag-proof-opt-a/evidence.sha256': '68d38f32989bd23990d2d60c069040f28f69cdfd827f4823e2cb57f50134a238',
    'tag-proof-san-a/evidence.sha256': 'ef545c80096586ea7a19c1f4c04de734e32b2bd7af0a223c8f52cd86424f104a',
    'counts-v1/evidence.sha256': '666615623571e9888e251ce75cc2f1f8394965017c68f93023c70ca637a2653e',
    'archives-v1.log': '2876992dcd59bfc49f60772730b7b1d5ca3caff8c8484c07acf1a1c558e5c4c8',
    'exits-v1.log': '2b7a0ba0447bc2c8a486b2377c55daeb753be836ba92b9756f49e78acfcfc0ce',
    'ledger-v5/result.json': '62a519cc8a904344d167a96babc698c4cbd336870908c4b1fee54eb7f856807d',
    'ledger-v6/result.json': 'd422b209b4fa999acdc98800a1b84207a18799b12c7f9e12da5ce574e598fd53',
    'ledger-v7/result.json': 'bb6ad3d8a0ef58299b9fa168a5f8c6902330a55d9d94fb82055a24b78e7ddcbb',
    'ledger-v8/result.json': 'fbe632e9b29f39eecfed08bfabca3a2feb463c335724ddb66ffbdc61d5902bf3',
    'ledger-v6-inputs.sha256': '5da9929fe0d4a5014cf9af35ae93e970b06357a5e1d40b01737828e1f84f08ef',
    'ledger-v7-inputs.sha256': '669a822319e4f05465c1f91244fd48e85ef8c57e11f4060c6273147216ad74d3',
    'ledger-v8-inputs.sha256': 'f8d53e915d4e141ef0e4a55aec1c7b8c0c0ead46f5e4902dc68111af312ad052',
    'placement-v7.log': '4a8f60f6b34df677f11206a48eeb593037f748e76602bcbf1e995923210d04e7',
    'placement-v10.log': 'c5f6e4ec66f0a1c16231e8fd5c6320c00d96393559b9f24bab2929d2971e746a',
    'phases-v1.log': '317e01b28aa3f322355e1533f6cad3f7e7395488c9f2563de0a6e6a7413f1364',
    'sealed-tag-a4/live.sha256': 'cce020a878f98a50072985d7964c2172fcfea2d09402530ae333208d5600d576',
    'sealed-tag-b4/live.sha256': 'cce020a878f98a50072985d7964c2172fcfea2d09402530ae333208d5600d576',
}
need = ledger.need


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check(path, *manifest):
    subprocess.run(['sha256sum', '--quiet', '-c', *map(str, manifest)], cwd=path, check=True)


def read(path):
    return json.loads((BASE/path).read_bytes())


def source(version, path, digest):
    # Keep historical parser and adapter identities confined to the two
    # immutable legacy manifests. Never fall back for a different version.
    need(version in (6,7,8) and SOURCE.resolve() == HERE, 'unknown version or workspace')
    if path == SOURCE/'ledger.py' and version in (6,7):
        need(digest == '3308c962aa8f8fb1e4cffe75003c38cb704442e518901a276e4e7e2402611d5a',
             'unrecognized historical ledger')
        path = BASE/'collector-b/tools/hy41/slots/serve/ledger.py'
    elif path == SOURCE/'independent.py' and version == 6:
        need(digest == '590ba73676faea27072df54e49706c79ca65d8cb9f48e5af0e0a6d3a143dc3b4',
             'unrecognized historical adapter')
        path = BASE/'sealed-tag-a3/build/engines/hy41/independent.py'
    need(not path.is_symlink() and sha(path) == digest, 'source drift '+str(path))
    return path


def ledger_sources(version):
    file = f'ledger-v{version}-inputs.sha256'
    data = (BASE/file).read_bytes()
    need(hashlib.sha256(data).hexdigest() == KNOWN[file], 'unrecognized ledger manifest')
    result = []
    for line in data.decode().splitlines():
        digest, raw = line.split('  ', 1)
        result.append(str(source(version,Path(raw),digest)))
    return result


def verify():
    for path, digest in KNOWN.items():
        need(sha(BASE/path) == digest, 'changed CPU receipt '+path)
    identity = read('identity-tag-v1/native.json')
    need(identity['offline'] and not identity['hardware'] and not identity['certified'] and
         len(identity['objects']) == 10 and identity['expected_registrations'] == 591 and
         sha(BASE/'identity-tag-v1/expected_modules.sha256') == identity['expected_modules'],
         'invalid paired inventory')
    for name in ('tag-host-a1', 'tag-host-b1'):
        host = BASE/name
        for path, digest in identity['files'].items():
            need(sha(host/path) == digest, 'changed host file '+str(host/path))
        for obj, digest in identity['objects'].items():
            need(sha(host/'build/obj'/obj) == digest, 'changed object '+obj)
        check(host, 'verified.sha256', 'runtime.sha256', 'inputs.sha256')
        check(host/'source', '../candidate.sha256', '../guard.sha256', '../source.sha256')
    for name in ('sealed-tag-a4', 'sealed-tag-b4'):
        engine = BASE/name/'build/engines/hy41'
        need(sha(engine/'hy41_flash') == identity['files']['build/hy41_flash'] and
             sha(engine/'guarded.py') == 'ab376b29fca20cce8a942d1e4f31c9333776b542d29122d92f1f68efbe30c9d6' and
             sha(engine/'independent.py') == '5e4598413253003e2473e5aa5b9b999769f615f5438bc61d8152b9ff00db2148',
             'private packaged source drift')
    for name in ('tag-proof-opt-a', 'tag-proof-san-a', 'proof-v1'):
        check(BASE/name, 'evidence.sha256', 'fixtures.sha256')
    check(BASE/'counts-v1', 'evidence.sha256')
    check(BASE/'tag-host-a1/source', BASE/'counts-v1/inputs.sha256')
    sources = {i: ledger_sources(i) for i in (6,7,8)}
    for version in ('ledger-v5', 'ledger-v6', 'ledger-v7', 'ledger-v8'):
        summary = read(version+'/result.json')
        need(summary['cpu_fixture'] and not summary['hardware'] and not summary['certified'],
             'unmarked CPU receipt')
        for width in ('2', '4'):
            wave = read(f'{version}/wave-{width}.json')
            need(sha(BASE/f'{version}/wave-{width}.log') == summary[width]['sha256'] and
                 ledger.exact(wave['steps_by_width'], summary[width]['steps']) and
                 wave['full_steps'] == summary[width]['common'] and
                 wave['cpu_fixture'] and not wave['certified'] and
                 all(x['aggregate_tps'] is None for x in wave['common_runs']) and
                 all(x['decode_tps'] is None for x in wave['requests'].values()),
                 'wrong ledger replay '+version)
    early = test_archives.prove(ROOT)
    exits = test_exits.run(BASE/'tag-proof-opt-a', BASE/'tag-proof-san-a')
    need(ledger.exact(early, read('archives-v1.log')) and ledger.exact(exits, read('exits-v1.log')),
         'retained controls diverged')
    placement, _ = json.JSONDecoder().raw_decode((BASE/'placement-v10.log').read_text())
    need(placement['cpu_fixture'] and not placement['hardware'] and not placement['certified'] and
         placement['stages'] and placement['counters'] and
         placement['retained_supervisor']['rejected']+sum(
             placement[str(w)][name] for w in (2,4) for name in
             ('framing_faults','launch_faults','schedule_faults')) == 460,
         'unknown placement controls')
    return dict(cpu_only=True, tagged_hardware=False, activated=False, certified=False, campaigns=KNOWN,
                engine=identity['files'], objects=identity['objects'], modules=identity['expected_modules'],
                archived_controls=early, transport=exits, lifecycle=read('ledger-v8/result.json'),
                placement=placement, phases=read('phases-v1.log'), ledger_sources=sources,
                source_hashes={str(p.relative_to(HERE)):sha(p) for p in sorted([
                    HERE/'NATIVE.md', HERE/'ledger.py', HERE/'retained.py', HERE/'placement.py',
                    HERE/'test_placement.py', HERE/'test_ledger.py', HERE/'test_archives.py', HERE/'test_phases.py',
                    HERE/'test_exits.py', HERE/'count_checks.sh', HERE/'native_proof.py'])})


if __name__ == '__main__':
    need(len(sys.argv) == 1, 'cold replay has no launch arguments')
    print(json.dumps(verify(), sort_keys=True, indent=2))
