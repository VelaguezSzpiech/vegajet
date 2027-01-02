#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""One native 2x or 4x raw diagnostic inside a pre-existing, approved HY41 prod TP3 job.

--check-only checks historical controls, CPU proofs, binary and asset identity
without a GPU lease, device access or loading a native engine. It does not
grant permission to run. This diagnostic never queues or recovers a card.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_slots import read_batch, verify  # noqa: E402
from canary import mirror_failures, sha, write  # noqa: E402
from cases import boundary, fingerprint  # noqa: E402
from compare import compare, parse_line, read_trace, require  # noqa: E402
import batch_monitor
import stripe_watch

CASES = {'a2633': 2633, 'b3497': 3497}
CONTEXT = 262144
BULK = Path('/srv/dev-bulk/builds/hy41/cert-1229-1229')
MODEL = Path('/srv/ai/work/hy41-cert-1229-1229')
BUDGET = 12
BASE = (28554136576, 28487334144, 28455893248)
EXTRA = 2340096000
PROJ = Path('/srv/dev/projects/hy41-flash')
STOP = [PROJ / 'CARDS_DOWN', PROJ / 'prod/work/NO-CARDS',
        Path('/var/lock/vegajet/PAUSED'), Path.home() / 'local-ai/run/TRIPPED',
        Path.home() / 'local-ai/run/NO-GPU-STOP']
CODE = ('one-base', 'k-attn', 'k-en3', 'k-walk', 'k-en3-rt', 'k-exp', 'k-one')
NATIVE = Path('slots/raw-v2-p1')
PROOFS = Path('slots/proofs-v2-p1')
SUP = Path('live6n-readonly/build/engines/hy41')
PINS = {
    'slots/cpu-room-v2c/room': 'a281672f59781c1d1c844ea61229aea22910be977387ed8affa71cdf2f083de6',
    'slots/cpu-room-v2c/sources.sha256': '8e0a2cb61360fdfddcc8df181a95ad47986c1082a4862610b9f34fe7f8dfc365',
    'slots/cpu-room-v2c/room.log': '6edd4654784f92102826c3415b64ba234ca14cec469bd43cec2b79b787a22422',
    'slots/cpu-room-v2c/room.rc': '9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa',
    'slots-control-ledger.json': '517ec6f57f38c02e37655862930ac3c41ec8d7dd9030c682bc8c8970216252f8',
    'live6n-readonly/build/engines/hy41/guarded.py': 'ab376b29fca20cce8a942d1e4f31c9333776b542d29122d92f1f68efbe30c9d6',
    'slots/raw-v2-p1/source/core/heat_frame.hpp': '5bac775d4ea0e0e1d6b50076aac35edcf42a9a7a2f3298f698ea427cbfeb5062',
    'assets.json': 'a90fa360bef547964a5bc814b8f01cd33d00505ecb7950414d5e8f9bbdae716a',
    'weights.sha256': '2ebe20b51e3e5ec996cd66705e81f98f06468bbf39ea9286798b3eae45a934b2',
    'slots/raw-v2-p1/build/hy41_flash': '0fe12a74116ec58ee014910c8941c9116e8bb5b5e27c27a506bd05d051dbfcc6',
    'slots/raw-v2-p1/runtime.sha256': '4a56e8076c1ff99661d811d71decf8950c2c98ae56baa670446d9481ed9faf76',
    'slots/raw-v2-p1/guard.sha256': '6b41940fbcfaf8751dcce31854aadf7c0dc0816494014012c3127aee3b698b94',
    'slots/raw-v2-p1/candidate.sha256': 'f6cc2a77800e169afc311b556bd7a75c73bd4c30705684c16e9c402f67425011',
    'slots/raw-v2-p1/inputs.sha256': '689c9ea75074ce5e5030832144e9c07258ecfa244c6313ac72ae9e1065435776',
    'slots/proofs-v2-p1/proofs.sha256': '6a5a97c35d0404bdce3f02ec45d1690aa47798d23582e0144ccb408e71ae4a28',
    'slots/proofs-v2-p1/fixtures.sha256': 'c62f82fc25a665f5cceba6abd104ebdacfea1ff7f228ede93f4fed354cf755a5',
    'live6n-readonly/build/engines/hy41/runtime.sha256': '352dbdda348d90dfb571760fdfdf089e669ec8ffa74a0e894b9b1c3ff5930c66',
    'r2633b/result.json': '2b258f281a8d27fd367be2af8f53fe0f1e57b9678de97c5bc3d8c105ed39367b',
    'r2633b/server.log': 'c63afe8dffea8892b1973c9c2dd868a08ccdc76de68132fd13c96bf4cf6e0bb3',
    'r3497b/result.json': 'b3b907e5e88955d08daaa1a07e09f7cfc3e0bb0dfea6ca7eac966f96c4ac3d97',
    'r3497b/server.log': 'c02df5fb58449d2abe9bff593f9649859ff50e8160552e5fa7f3adeda41ccd87',
}


# KFD shutdown runs after the native PASS line and after the main function
# has chosen its exit status. A zero return alone cannot vouch for teardown.
TEARDOWN = ('quarantin', 'sdma fence timeout', 'release refused', 'teardown incomplete', 'incomplete teardown',
            'left to process teardown', 'uncertain submission', 'driver cleans up',
            'queue destroy failed', 'failed to destroy queue', 'unverified release',
            'shutdown failed', 'not drained')
FAULTS = ('completion failed gpu', 'fatal', 'hy41 guard refusal', 'stopped',
          'address check: failed', 'thermal heartbeat missing', *TEARDOWN)


def check_diagnostics(lines, *, relay=False):
    """Reject the entire run, including any late destructor errors."""
    first = None
    for line in lines:
        lower = line.lower()
        if any(s in lower for s in FAULTS):
            if relay and any(s in lower for s in TEARDOWN):
                print(line.rstrip(), file=sys.stderr, flush=True)
            if first is None:
                first = line.strip()
    require(first is None, f'unsafe native diagnostics: {first}')


def stat_key(path):
    s = path.stat()
    return [s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_dev, s.st_ino]


def assets(root, model):
    # The archived SHA256 digests cover 124 GB. Revalidate physical identity
    # and nanosecond mtime/ctime against that offline hash pass on both sides
    # of the run. Never rehash the model while holding a short lease.
    archive = json.loads((root / 'assets.json').read_text())
    require(Path(archive['model']).samefile(model), 'wrong pinned model view')
    rows = (root / SUP / 'models.size').read_text().splitlines()
    sums = (root / 'weights.sha256').read_text().splitlines()
    require(len(rows) == len(sums) == len(archive['files']) == 7, 'asset list mismatch')
    paths = []
    for item, sum_line, rec, sub in zip(archive['files'], sums, rows,
                                        ('', '', 'engram', 'dfly2.1', 'dfly2.1', 'overlay', 'overlay')):
        size, source = rec.split(maxsplit=1)
        digest, hashed = sum_line.split(maxsplit=1)
        target = model / sub / Path(source).name
        require(source == hashed == item['file'] and digest == item['sha256']
                and target.is_file() and target.samefile(source)
                and int(size) == item['stat'][0] and stat_key(target) == item['stat'],
                f'weights changed since hash pass: {target.name}')
        paths.append(target)
    return paths[:5]  # stock only, no overlay


def validated_manifest(folder, file, cwd=None):
    subprocess.run(['/usr/bin/sha256sum', '-c', '--strict', '--quiet', str(folder / file)],
                   check=True, cwd=cwd or folder, timeout=8)
    return {path: digest for digest, path in (line.split(maxsplit=1)
            for line in (folder / file).read_text().splitlines())}


def preflight(root, model):
    for name, digest in PINS.items():
        require(sha(root / name) == digest, f'unexpected image or evidence: {name}')
    stage, proof, guard = root / NATIVE, root / PROOFS, root / SUP
    for p in (stage, proof):
        require(p.with_suffix('.rc').read_text().strip() == '0', f'failed CPU gate {p.name}')
    cpu = root / 'slots/cpu-room-v2c'
    validated_manifest(cpu, 'sources.sha256')
    require(sha(HERE / 'test_cpu_room.py') ==
            '4e066ed6f7b55c2f635a0929db0e943cc0e021efb15112370b48ab77c67c5a47'
            and '13 negative admissions' in (cpu / 'room.log').read_text(),
            'CPU-only room replay incomplete')
    native = validated_manifest(stage, 'runtime.sha256')
    validated_manifest(stage, 'inputs.sha256')
    for name in ('guard.sha256', 'candidate.sha256'):
        validated_manifest(stage, name, stage / 'source')
    for name in ('proofs.sha256', 'fixtures.sha256'):
        validated_manifest(proof, name)
    require(not (proof / 'absent.list').stat().st_size and
            'PASS independent scalar reference descriptors=470772' in (proof / 'opt.log').read_text()
            and all(sha(proof / (p + 'opt.log')) == sha(proof / (p + 'san.log')) for p in ('', 'turns-')),
            'incomplete CPU descriptor or kernel coverage')
    runtime = validated_manifest(guard, 'runtime.sha256')
    require((guard / 'diagnostic').read_text().strip() == '1', 'expected split diagnostic supervisor')
    subprocess.run([sys.executable, '-I', '-B', str(guard / 'resolve.py'), str(model)],
                   check=True, timeout=8)
    kernels = {p: d for p, d in runtime.items() if p.endswith('.hsaco')}
    shipped = {str(p.relative_to(guard)) for name in ('mod', 'pmod')
               for p in (guard / name).glob('*.hsaco')}
    require(set(kernels) == shipped and len(shipped) == 198, 'unlisted or missing hsaco')
    for f in [*kernels, 'models.size', 'arm.txt', *(n + '.txt' for n in CODE)]:
        require([v for p, v in native.items() if p.endswith('/' + f)] == [runtime[f]],
                f'candidate differs from raw6n {f}')
    return assets(root, model), kernels


def boundary_bits(trace):
    return dict(first=trace['rows'][0], last=trace['rows'][-1])


def hsacos(body, kernels, build=None):
    events = re.findall(r'^\[vegajet::kfd\] hsaco manifest ok: \(([^,]+), ([a-f0-9]{64})\)$', body, re.M)
    seen = Counter()
    for path, digest in events:
        q = Path(path)
        key = '/'.join(q.parts[-2:])
        require(kernels.get(key) == digest and (build is None or q == build / key),
                'unmatched runtime kernel asset: ' + key)
        seen[key] += 1
    require(len(seen) == 197 and set(seen.values()) == {3}, 'incomplete three-rank kernel receipts')
    return sorted(seen)


def arena(body, extra):
    base, = re.findall(r'^START address (0x[a-f0-9]+), context 262144, arena ([0-9.]+) GiB$', body, re.M)
    slide, = re.findall(r'^\[vegajet::kfd\] START address (0x[a-f0-9]+) slide=([0-9]+) arena=([0-9.]+) GiB$',
                        body, re.M)
    va = int(base[0], 16)
    require(va != 0 and va % 0x200000 == 0 and va >> 39 == int(slide[1])
            and (slide[0], slide[2]) == base, 'inconsistent KFD and native arena addresses')
    used = re.findall(r'^ROOM card ([0-2]): (\d+) bytes taken of the arena$', body, re.M)
    expected = [(str(i), str(x + extra)) for i, x in enumerate(BASE)]
    require(used == expected, f'actual native terminal arena bytes differ: {used} vs {expected}')
    admission = re.findall(r'^ROOM card ([0-2]): (weights .*) \| sum ([0-9.]+) MiB of '
                           r'([0-9.]+) MiB, ([0-9.]+) MiB free$', body, re.M)
    require([a[0] for a in admission] == ['0', '1', '2'], 'missing room admission')
    for c, parts, total, cap, free in admission:
        require((f'private raw slot caches {extra / 2**20:.1f} MiB' in parts) == bool(extra)
                and abs(float(total) - (BASE[int(c)] + extra) / 2**20) < 1.05
                and 0 < float(cap) <= 30772 and float(free) >= 200
                and abs(float(total) + float(free) - float(cap)) < .2, 'missing private arena reserve')
    require('ORDER of the weights: decode, 477 + 477 + 477 places held' in body
            and 'draft weights on the cards: Q8_0 only' in body, 'unexpected order or weights')
    if extra:
        bounded, = re.findall(r'^BOUNDED_ROOM slots=2 context=262144 bytes=(\d+) reserve=209715200$', body, re.M)
        require(int(bounded) == 31534874624 == int(float(admission[0][3]) * 2**20)
                and all(int(bounded) - int(n) >= 200 * 2**20 for _, n in used),
                'early planner and actual room do not agree')
    checked, = re.findall(r'^address check: (\d+) launches PASS$', body, re.M)
    require(int(checked) > 0, 'address check disabled')
    return dict(checked_launches=int(checked), base=base[0], slide=int(slide[1]), bytes=[int(x) for _, x in used],
                reserve_mib=[float(a[-1]) for a in admission])


def check_control_sources(digests):
    # The historic canary predates four lines of late KFD checks in
    # read_peaks(). Pin both versions. Rescan each archived log below.
    accepted = {
        'canary.py': ('963878f5e0924b9b3b251c6848056184661012ea3ce2f3a1987ea72562c873b3',
                      'da9a23a7a83d33cfb53b9f686e0ba167427307cf6df3ec13d52352ac44035706'),
        'cases.py': ('8a257a1e058375322616f68699d72105bc1d5373740d285c8baedf6dc49cb915',) * 2,
        'compare.py': ('e1be038eb197d657b0fd985e6901b931622d341a3812f8eb1ac14d98a765f2a6',) * 2,
    }
    for name, (historical, current) in accepted.items():
        require([d for p, d in digests.items() if Path(p).name == name] == [historical]
                and sha(HERE.parent / 'determinism' / name) == current,
                f'reference comparator module changed: {name}')


def controls(root, kernels):
    ledger = json.loads((root / 'slots-control-ledger.json').read_text())
    require(sha(root / 'slots-control-ledger.json') == PINS['slots-control-ledger.json'], 'ledger differs')
    refs, streams, loaded, jobs = {}, [[], []], [], set()
    for name, n in CASES.items():
        folder = root / f'r{n}b'
        metadata = json.loads((folder / 'result.json').read_text())
        manifest = json.loads((folder / 'manifest.json').read_text())
        entry = ledger[folder.name]
        job = entry['job']
        rc = folder.name + '.rc'
        require(set(entry['sha256']) == {rc, 'server.log', 'result.json', 'manifest.json'}
                and (root / rc).read_text().strip() == '0', 'incomplete control artifacts')
        for file, digest in entry['sha256'].items():
            require(sha((root if file == rc else folder) / file) == digest, f'unsealed serial artifact {file}')
        require(job['id'] == metadata['job'] == manifest['job'] and job['id'] not in jobs
                and job['id'] != os.getenv('GPUQ_JOB_ID') and job['state'] == 'drained'
                and job['cards'] == [0, 1, 2] and job['mask'] == 7 and job['loads'] == 1
                and job['op'] == 'run' and job['purpose'] == 'hy41-prod-' + folder.name
                and job['created'] <= metadata['started'] <= job['changed'], 'wrong control job')
        jobs.add(job['id'])
        cmd = manifest['command']
        require(cmd == metadata['command'] and manifest['sha256'] == metadata['sha256']
                and cmd[1:4] == ['serve', 'hy41', '--model'] and cmd[5:9] == [
                    '--ctx', '262144', '--stock', '--port']
                and cmd[10:] == ['--trace-committed', '2', '--reset-far-padding']
                and str(n) == manifest['section'] == metadata['section'],
                'wrong control runtime, mode or process')
        check_control_sources(manifest['sha256'])
        require(metadata['verdict'] == 'OBSERVED_MATCH' and metadata['reset'] is True
                and metadata['trace_level'] == 2 and metadata['server_exit'] == metadata['exit'] == 0
                and metadata['server_sha256'] == sha(folder / 'server.log'), 'unverified serial control')
        body = (folder / 'server.log').read_text()
        check_diagnostics(body.splitlines())
        require('PRIVATE_' not in body and body.count('engine ended with 0') == 1,
                'not a successful independent serial process')
        arena(body, 0)
        images = hsacos(body, kernels)
        require(not loaded or loaded == images, 'serial controls load different code')
        loaded = images
        trace = read_trace(body.splitlines(True))
        samples = metadata['samples']
        require(len(samples) == len(trace) == 2, 'missing first or warm serial control')
        refs[name] = []
        digest, tag = fingerprint(boundary(n))
        for i, sample in enumerate(samples):
            label = sample['server_case']
            t = trace[label]
            b = t['begin']
            require(sample['sha256'] == digest and sample['input'] == tag == b['input']
                    and sample['ids'] == [r['id'] for r in t['rows']]
                    and sample['cold_process'] == (i == 0) and b['prompt'] == n
                    and b['context'] == CONTEXT and b['kv'] == 8 and b['budget'] == BUDGET
                    and b['reset'] == b['detail'] == 1 and t['end']['reason'] == 'length',
                    'serial setup mismatch')
            refs[name].append(t)
            streams[i].append([s for s in body.splitlines(True)
                               if s.startswith('HY41V2 ') and parse_line(s)[1]['case'] == label])
        require(compare(*refs[name], raw_off=True)['diagnostic_match'], 'first/warm drift')
    require(len(jobs) == 2, 'distinct serial runs required')
    return refs, streams, loaded


def command(root, paths, out, *, striped=False, names=None):
    guard = root / SUP
    a, b, engram, draft, q8 = paths
    selected=list(CASES if names is None else names)
    if striped:
        require(selected==['a2633','b3497','c2177','d2306'],'unrecognized private striped inputs')
        host=root/'slots/stripes-v4-p1/build/hy41_flash'
    else:
        require(selected==list(CASES),'unrecognized private pair')
        host=root/NATIVE/'build/hy41_flash'
    cmd = [host,'--striped-raw' if striped else '--independent-raw',len(selected),
           '--model', a, '--table', b, '--table-copy', engram,
           '--mod', guard / 'mod', '--prompt-mod', guard / 'pmod', '--prompt-way', 31,
           '--prompt-rows', 128, '--context', CONTEXT, '--cache', 'q8', '--router-bf16',
           '--check-bounds', '--code-list', ','.join(str(guard / (n + '.txt')) for n in CODE),
           '--draft', draft, '--draft-q8', q8, '--spec-conf', '0.80',
           '--arm', (guard / 'arm.txt').read_text().strip()]
    for name in selected:
        cmd.extend(['--case', f'{name}:{out}/{name}.ids:{BUDGET}'])
    return list(map(str, cmd))

def entrypoint(slug):
    require(re.fullmatch(r'slots[24][a-z0-9]{1,14}',slug),'unrecognized bounded run')
    return [sys.executable,'-I','-B',str(HERE/'stripe_watch.py'),slug]

def sources():
    files=[HERE/name for name in ('canary_slots.py','stripe_watch.py','batch_monitor.py','compare_slots.py')]
    files+=[HERE.parent/'determinism'/(x+'.py') for x in ('canary','compare','cases')]
    files+=[HERE.parent/'campaign'/(x+'.py') for x in ('live','attest','transcript','proposals','drain')]
    return {f.name:sha(f) for f in files}

def recheck_child(slug):
    require(re.fullmatch(r'slots2[a-z0-9]{1,14}',slug) and os.getuid()>0 and
            os.getenv('GPUQ_CARDS')=='0,1,2' and os.getenv('VJ_ALLOW_GPU')=='1' and
            re.fullmatch('[0-9a-f]{32}',os.getenv('GPUQ_JOB_ID','')),'wrong job or pair name')
    out=BULK/slug
    require(out.is_dir() and not out.is_symlink() and out.stat().st_uid==os.getuid(),
            'foreign batch output')
    no_stop()
    paths,kernels=preflight(BULK,MODEL)
    controls(BULK,kernels)
    r=batch_monitor.drain.strict_json((out/'manifest.json').read_bytes())
    ids={name:fingerprint(boundary(n))[0] for name,n in CASES.items()}
    native=command(BULK,paths,out)
    require(r['job']==os.environ['GPUQ_JOB_ID'] and r['command']==native and
            r['supervisor']==entrypoint(slug) and r['pins']==PINS and r['modules']==sources()
            and r['settings']==settings() and all(os.getenv(k)==v for k,v in settings().items()) and
            r['prompt_sha256']==ids and all(sha(out/(k+'.ids'))==v for k,v in ids.items()),
            'changed native command, source, environment or prompt')
    return out,native

def settings():
    return dict(VJ_VA_SLIDE='1', VJ_HY41_RMP='1', VJ_HY41_FAR_ONE='1',
                VJ_HY41_FAR_QUERY='1', VJ_HY41_DIRECT='4', VJ_HY41_LOAD='fast',
                VJ_CODE_VRAM='1', VJ_VRAM_KERNARG='1', HY41_TRACE_COMMITTED='2',
                HY41_RESET_FAR_PADDING='1')


def audit_batch(lines, refs, streams, report):
    lines = list(lines)
    check_diagnostics(lines)
    batch, _ = read_batch(lines)
    require(list(batch) == list(CASES), 'different slot identity')
    result = report['comparisons'] = {}
    ok = True
    for name, t in batch.items():
        comparisons = [compare(ref, t, raw_off=True) for ref in refs[name]]
        d = result[name] = dict(control=boundary_bits(refs[name][0]), candidate=boundary_bits(t),
                               first=comparisons[0], warm=comparisons[1])
        d['same_diagnostic_coverage'] = all(
            t['tiles'].keys() == ref['tiles'].keys() and t['selections'].keys() == ref['selections'].keys()
            and t['begin'] == ref['begin'] and t['end'] == ref['end'] for ref in refs[name])
        ok &= d['same_diagnostic_coverage'] and all(v['diagnostic_match'] for v in comparisons)
    if ok:
        checks = [verify(lines, sample) for sample in streams]
        require(checks[0] == checks[1], 'serial control summaries disagree')
        report['comparison_summary'] = checks[0]
    return ok


class AdmissionStopped(ValueError):
    pass


def local_stops():
    for path in STOP:
        try:
            path.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise AdmissionStopped(f'cannot inspect stop flag {path}') from exc
        raise AdmissionStopped(f'active stop flag {path}')


def no_stop():
    # HOLD lives in a broker-private directory. Its authoritative signal
    # for the worker account is the managed status of the admission service.
    # This never confers ownership. gpuq verify is still mandatory.
    local_stops()
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError('duplicate broker field')
        return obj

    def invalid(value):
        raise ValueError(f'invalid broker number {value}')

    try:
        body = subprocess.check_output(['/usr/local/bin/gpuq', 'status', '--json'],
                                       timeout=2, stdin=subprocess.DEVNULL)
        snapshot = json.loads(body, object_pairs_hook=unique, parse_constant=invalid)
    except (OSError, ValueError, RecursionError, subprocess.SubprocessError) as exc:
        raise AdmissionStopped('broker status unavailable or malformed') from exc
    if (type(snapshot) is not dict or snapshot.get('mode') != 'managed'
            or type(snapshot.get('jobs')) is not list):
        raise AdmissionStopped('broker status closed or malformed')
    local_stops()


def run(args):
    opts = ('GPUQ_JOB_ID', 'GPUQ_CARDS', 'VJ_ALLOW_GPU')
    if not args.check_only and (not os.getenv(opts[0]) or os.getenv(opts[1]) != '0,1,2'
                                or os.getenv(opts[2]) != '1'):
        print('REFUSE: requires existing project-approved HY41 prod TP3 job', file=sys.stderr)
        return 75
    if not args.check_only:
        no_stop()
        require(not any(k in os.environ for k in ('LD_PRELOAD', 'LD_AUDIT', 'ROOM_COUNT',
                    'HY41_BEST', 'HY41_HEAT', 'HY41_OVERLAY_BASE')), 'unexpected canary override')
    start = time.monotonic()
    root, model = args.root.absolute(), args.model.absolute()
    bulk = Path(os.environ.get('DEV_BULK') or '/srv/dev-bulk') / 'builds/hy41'
    require(root.resolve().parent == bulk.resolve() and root.name == 'cert-1229-1229',
            'unrecognized HY41 evidence tree')
    require(1 <= args.timeout <= 145, 'reserve time for card.sh startup and supervisor teardown')
    os.umask(0o077)
    if args.striped:
        import canary_stripes as variant
    else:
        variant = sys.modules[__name__]
    width = 4 if args.striped else 2
    cases = variant.CASES
    require(len(cases) == width, 'wrong input count')
    paths, kernels = variant.preflight(root, model)
    refs, streams, loaded = variant.controls(root, kernels)
    require(tuple(refs) == tuple(cases) and all(len(v) == 2 for v in refs.values()),
            'missing serial controls')
    print('CPU controls', json.dumps({n: boundary_bits(x[0]) for n, x in refs.items()}), flush=True)
    if args.check_only:
        print('PASS CPU-only, frozen binary and split guard, 7 weight identities, 198 hsacos, '
              f'{width*2} archived raw controls. No queue or device access.')
        return 0
    require(args.out is not None, 'need a fresh result directory')
    out = args.out.absolute()
    require(out.parent == BULK and root == BULK and model == MODEL
            and re.fullmatch('slots' + str(width) + '[a-z0-9]{1,14}', out.name)
            and args.timeout == 145, 'unrecognized run path, width or timing policy')
    no_stop()
    if subprocess.run(['/usr/local/bin/gpuq', 'verify'], timeout=5).returncode:
        return 75
    out.mkdir(mode=0o700, exist_ok=False)
    prompt_sha = (variant.fingerprints() if args.striped else
                  {name: fingerprint(boundary(n))[0] for name, n in cases.items()})
    for name, n in cases.items():
        tokens = variant.SLOTS[name].prompt if args.striped else boundary(n)
        path = out / (name + '.ids')
        with path.open('xb') as f:
            f.write(struct.pack(f'<{n}I', *tokens))
        require(sha(path) == prompt_sha[name], 'case write error')
    cmd = variant.command(root, paths, out)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('VJ_', 'HY41_', 'VEGAJET_', 'M5N_')) or
           k in ('VJ_GPU_DEVICES', 'VJ_ALLOW_GPU')}
    supervisor=entrypoint(out.name)
    env.update(settings())
    log = out / 'server.log'
    report = dict(verdict='FAILED', device_certification=False, outer_drain_verified=False,
                  provisional=True, stock=True, speculation=False,
                  cache='off', context=CONTEXT, settings=settings(), timeout=args.timeout,
                  prompt_sha256=prompt_sha, slot_order=list(cases), width=width, budget=BUDGET,
                  job=os.environ['GPUQ_JOB_ID'], command=cmd, pins=variant.PINS, started=time.time(),
                  modules=variant.sources(),supervisor=supervisor)
    write(out / 'manifest.json', report)
    done = threading.Event()
    mirror = threading.Thread(target=mirror_failures, args=(log, done), daemon=True)
    proc, signals, rc = None, [], 1

    def stop(signum, frame):
        signals.append(signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        with log.open('xb') as stream, (out/'supervisor.log').open('xb') as errors:
            mirror.start()
            no_stop()
            require(not signals and time.monotonic() - start < args.timeout, 'interrupted before launch')
            proc = subprocess.Popen(supervisor, stdin=subprocess.DEVNULL, stdout=stream,
                                    stderr=errors, env=env)
            next_status = time.monotonic() + 1
            while proc.poll() is None:
                if time.monotonic() - start >= args.timeout:
                    signals.append(signal.SIGALRM)
                if signals:
                    raise InterruptedError('guarded run interrupted or timed out')
                if time.monotonic() >= next_status:
                    no_stop()
                    next_status = time.monotonic() + 1
                else:
                    local_stops()
                done.wait(.1)
            require(proc.returncode == 0, f'guarded native exit {proc.returncode}')
        no_stop()
        stdout=log.read_text()
        stderr=(out/'supervisor.log').read_text()
        report['monitor']=batch_monitor.parse(out,stdout,stderr)
        body=stdout+stderr
        check_diagnostics(body.splitlines())
        peak, = re.findall(r'^peak HBM, junction, VrMem1 raw (\[[0-9, ]+\])$', body, re.M)
        values = report['peaks_hbm_junction_vrmem1_raw'] = json.loads(peak)
        limits = (min(72, int(env.get('GUARD_MEM', 72))), min(81, int(env.get('GUARD_JUNCTION', 81))), 126)
        require(len(values) == 3 and all(type(v) is int and 0 < v < limit
                for v, limit in zip(values, limits)), 'invalid or unsafe peak readings')
        require(hsacos(body, kernels, root / SUP) == loaded, 'actual loaded modules differ from controls')
        if args.striped:
            room = (root / variant.PLANNER / 'room.log').read_text()
            report['arena'] = variant.results.arena(body, room)
        else:
            report['arena'] = arena(body, EXTRA)
            plan = lambda text: [l for l in text.splitlines()
                                 if re.match(r'^ROOM card [0-2]: weights |^BOUNDED_ROOM ', l)]
            require(plan(body) == plan((root / 'slots/cpu-room-v2c/room.log').read_text()),
                    'actual room plan differs from preflight')
        require(assets(root, model) == paths, 'physical weight identity changed')
        require(all(sha(out / (name + '.ids')) == digest for name, digest in prompt_sha.items()),
                'case identity changed at runtime')
        require(len(re.findall(r'^watcher trip 133 local stop 126$', body, re.M)) == 1,
                'missing device-bound watcher receipt')
        lines = body.splitlines(True)
        good = (variant.results.audit(lines, refs, report) if args.striped else
                audit_batch(lines, refs, streams, report))
        report['verdict'] = 'OBSERVED_MATCH' if good else 'HOLD_DRIFT'
        rc = 0 if good else 1
    except Exception as exc:
        if isinstance(exc, AdmissionStopped):
            rc = 75
        report['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        if proc is not None:
            # The supervisor owns the child group, signals it and waits for
            # complete teardown. Never kill its monitor or start another host.
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            report['server_exit'] = proc.wait()
            if proc.returncode == 75:
                rc = 75
        done.set()
        if mirror.ident is not None:
            mirror.join()
        for side in (log,out/'supervisor.log'):
            if not side.exists():continue
            # Always scan and relay the final complete log, even on exception,
            # interruption or a failed supervisor. Its child group has exited.
            report['server_sha256' if side==log else 'supervisor_sha256'] = sha(side)
            try:
                with side.open(errors='replace') as final_log:
                    check_diagnostics(final_log, relay=True)
            except ValueError as exc:
                report.update(verdict='FAILED', diagnostic_error=str(exc))
                rc = rc or 1
        if signals:
            report.update(signals=signals, verdict='FAILED')
            rc = 124 if signal.SIGALRM in signals else 75
        report.update(exit=rc, elapsed=time.monotonic() - start)
        write(out / 'result.json', report)
        print(report['verdict'], out / 'result.json', report.get('error', ''), flush=True)
    return rc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--striped', action='store_true',
                        help='use the fixed four-row stock Q8 host and its own serial references')
    parser.add_argument('--timeout', type=int, default=145)
    return run(parser.parse_args())


if __name__ == '__main__':
    try:
        sys.exit(main())
    except AdmissionStopped as exc:
        print(f'canary refused: {exc}', file=sys.stderr)
        sys.exit(75)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(f'canary refused: {exc}')
