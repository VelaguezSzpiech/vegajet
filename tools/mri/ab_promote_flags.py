#!/usr/bin/env python3
"""Recipe E arm-at-a-time bench. Offline unless --live is explicitly selected."""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import statistics
import subprocess as sp
import sys
import tempfile
import threading
import time

from vj_paths import ARMOR, CONFIG, MODELS, REPO, RUN, SWARM, WORK, cards

BUILD = REPO / 'build-gpu'
HS = BUILD / 'hsaco'
REF = SWARM / 'run04_recipe_e_1m_m12_clean'
OWNER = REPO / 'tools/mri/owner_guard.sh'
PINS = {
    'launch.json': '00b0a83420d9833a79689c7122e48d12f920d5967d62cdc195d85f978572ee73',
    'rpc_results.jsonl': '7852537ea45bcc71e389457d3be63838962c6bd12f5a23b9e32dc18f4b97fffb',
    'server.log': 'd8abc1dea789f11326f26cb2f5c4290dd921c6f9f63dfe1298d476c8308fbca7',
    'vegajet': '09f19bee334bc04d67d0a5b0e016ce06dc0d16b7ccee9f11ded8c3c0b0309857',
}
COOLDOWN = 42
ROUNDS = 3
FLAGS = {
    'dspark': ('VJ_DS41_DSPARK_ULTRA_V5', 'VJ_DS41_DSPARK_ULTRA_V6'),
    'verify': ('VJ_DS41_VERIFY_ROUTER_V2', 'VJ_DS41_VERIFY_WOA_PAIR12'),
    'rescue': ('VJ_DS41_PROSE_ROOT_RESCUE',),
    'engram': ('VJ_DS41_ENGRAM_PRELOAD_SCALES', 'VJ_DS41_ENGRAM_SPLIT_SUBMIT'),
}
# Additional code objects relative to the 197 distinct objects logged in run04.
EXTRA = {
    'dspark': ('vj_dspark_v5_moe', 'vj_dspark_v6'),
    'verify': ('vj_ds41_verify_macro_router_pipe', 'vj_ds41_verify_woa_pair12'),
    'rescue': ('vj_ds41_verify_tree_m', 'vj_ds41_verify_tree_idx_m',
               'vj_ds41_verify_tree_select_m', 'vj_ds41_verify_tree_mx4_m', 'vj_dspark_markov_tree'),
    'engram': (),
}
SYMBOLS = {
    'vj_ds41_verify_woa_pair12': 'vj_woa_w4_verify_pair12',
    'vj_ds41_verify_tree_m': 'vj_ds41_verify_rope_ring_tree_m12',
    'vj_ds41_verify_tree_idx_m': 'vj_ds41_verify_tree_commit_m12',
    'vj_ds41_verify_tree_select_m': 'vj_ds41_idx_select_fast_tree_m12',
}
CASES = ('Prose64', 'Code64', 'Repeat128')
STOP = []


class Refuse(Exception):
    pass


def need(ok, reason):
    if not ok:
        raise Refuse(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, digest):
    data = path.read_bytes()
    need(sha(data) == digest, f'changed input: {path}')
    return data


def certificate():
    # Pinned before parsing: never execute arbitrary argv/env from a mutable run folder.
    if 'VJ_AB_PINS_SHA256' in os.environ:
        local = json.loads(pinned(REF / 'pins.json', os.environ['VJ_AB_PINS_SHA256']))
        need(local.keys() == PINS.keys(), 'incomplete reviewed pins')
        PINS.update(local)
    launch = json.loads(pinned(REF / 'launch.json', PINS['launch.json']))
    data = pinned(REF / 'rpc_results.jsonl', PINS['rpc_results.jsonl'])
    rows = list(map(json.loads, data.splitlines()))
    log = pinned(REF / 'server.log', PINS['server.log']).decode()
    # Only use the approved Recipe E policy; rebind paths to this installation.
    from certify_giga_live import launch as policy, SPEED
    cmd, env = policy(SPEED, MODELS/'v4.1-flash-1214-recipe-e', BUILD/'vegajet', HS, False)
    for i in (0, 2, cmd.index('--hsaco-dir') + 1):
        launch['command'][i] = cmd[i]
    launch['env']['VEGAJET_DSPARK_SHORTLIST'] = env['VEGAJET_DSPARK_SHORTLIST']
    need(launch['command'] == cmd and launch['env'] == {k:v for k,v in env.items()
         if k.startswith(('VJ_', 'VEGAJET_'))}, 'not the certified Recipe E policy')
    need(len(rows) == 8 and len(objects(log)) == 197, 'incomplete run04')
    grants(log)
    clean_blocks(log, 1)
    for warm, clean in zip(rows[1:7:2], rows[2:7:2], strict=True):
        validate(warm, warm)
        validate(clean, clean)
        need(warm['output_sha256'] == clean['output_sha256'], 'unpaired certificate')
    return launch, rows, log


def environment(launch, arm, inherited):
    # Unset, not '=0': ROUTER_V2 inherits 'legacy' and several options test presence.
    env = {k: v for k, v in inherited.items() if not k.startswith(('VJ_', 'VEGAJET_', 'ARMOR_'))}
    env.update(launch['env'])
    env.update(dict.fromkeys(FLAGS[arm], '1'))
    return env


def objects(log):
    return Counter(re.findall(r'hsaco manifest ok: \([^\n]*/([^/\n]+\.hsaco), ([0-9a-f]{64})\)', log))


def grants(log):
    effective = re.findall(r'DS4\.1 policy requested: .*?effective: (.*)', log)
    expected = 'tp=3 ctx=1048576 slots=1 verify=12 cascade=1 head=fast prefill=native draft=dspark shortlist=env governor=1 p_min=0.20'
    need(len(effective) == 1 and set(expected.split()) <= set(effective[0].split()), 'effective policy drift')
    for mode in ('hybrid batch arena M=', r'batched verify M=2\.\.'):
        ranks = re.findall(r'VEGAJET_DS41_VERIFY: rank (\d+) ' + mode + r'(\d+)\b', log)
        need(sorted(ranks) == [('0', '12'), ('1', '12'), ('2', '12')], f'M12 grant: {ranks}')
    log = log.replace('serial verify (VEGAJET_LING_VERIFY=2..6 batches it)', '')
    need(not re.search(r'serial[ _-]+verify|verify[ _-]+serial|route=serial|DS41_VERIFY:.*keeping serial|'
                       r'T0 requested but not armed|every step verifies the linear chain|scale preload: skipped', log, re.I),
         'server reported fallback')


def clean_blocks(log, rounds):
    # The server omits MRI fields on clean replies even if process-level tracing leaked.
    blocks = log.split('spec_cascade: zero-tax match mode')[1:]
    need(len(blocks) == 6 * rounds, 'cascade count drift')
    for i, block in enumerate(blocks):
        steps = re.findall(r'spec_cascade: steps=([1-9]\d*)\b', block)
        need(len(steps) == 1, 'missing or duplicate cascade summary')
        if i % 2:
            need(not re.search(r'\[(?:ds41-verify|vj-dspark)-mri\]|(?:dspark|spec)_prof:', block), 'dirty clean server log')
        else:
            routes = re.findall(r'\[ds41-verify-mri\].*?route=(\S+).*?gpu_wait_ms=', block)
            need(len(routes) == int(steps[0]) and set(routes) <= {'verify', 'verify(stamped)'}, 'MRI route coverage')
    return blocks[1::2]


def activation(arm, log, base, manifest):
    loaded = objects(log)
    need(not base - loaded, 'missing or changed run04 module')
    extra = {name + '.hsaco' for name in EXTRA[arm]}
    need({name for name, digest in loaded if (name, digest) not in base} == extra, 'unexpected module set')
    for name in extra:
        need(loaded[name, manifest[name]] >= 3, 'missing TP3 load witness: ' + name)
    if arm == 'engram':
        need(re.search(r'scale preload: resident bytes=[1-9]\d*\b', log), 'Engram preload not resident')


def validate(ref, r):
    tag = ref['_tag']
    need(r.get('ok') is True and r.get('swapped') == [], tag + ': RPC failure or code swap')
    for key in ('prompt_tokens', 'completion_tokens', 'output_bytes', 'output_sha256'):
        need(r.get(key) == ref[key], f'{tag}: {key} mismatch ({r.get(key)!r})')
    need(r['completion_tokens'] == ref['_request']['n'], tag + ': short decode')
    for k in ('decode_ms', 'tok_s', 'max_tmem_c'):
        v = r.get(k)
        need(type(v) in (float, int) and 0 < v < math.inf, tag + ': invalid ' + k)
    need(r['max_tmem_c'] < 72, tag + ': TMem >=72 C')
    need(math.isclose(r['tok_s'], 1000 * r['completion_tokens'] / r['decode_ms'], rel_tol=1e-6), tag + ': timing drift')
    if ref['_request']['mri']:
        need(r.get('dspark_p_min') == 0.2 and r.get('spec_lines'), tag + ': missing warm profile')
        routes = [line for line in r.get('mri_lines', []) if '[ds41-verify-mri]' in line and 'gpu_wait_ms=' in line]
        need(routes and all('route=verify' in line for line in routes), tag + ': no batched verify witness')
    else:
        need(not any(k in r for k in ('spec_lines', 'mri_lines', 'dspark_p_min')), tag + ': instrumented clean')


def manifest_check(base):
    entries = {}
    for line in (HS / 'SHA256SUMS').read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        digest, size, name = line.split()
        need(name == Path(name).name and name not in entries, 'unsafe or duplicate manifest name')
        entries[name] = digest, int(size)
    files = list(HS.glob('*.hsaco'))
    need(files and {f.name for f in files} == set(entries), 'incomplete HSACO manifest')
    for f in files:
        need(not f.is_symlink() and f.is_file(), f'not a regular object: {f}')
        data = f.read_bytes()
        need(entries[f.name] == (sha(data), len(data)), 'manifest mismatch: ' + f.name)
    hashes = {k: v[0] for k, v in entries.items()}
    need(all(hashes.get(name) == digest for name, digest in base), 'run04 base HSACO drift')
    return hashes


def build_inputs():
    binary = pinned(BUILD / 'vegajet', PINS['vegajet'])
    pinned(REPO / 'tests/data/dspark_shortlist_32k.bin', '9f593e907aa974106dd6b934c2c5d3f22c05c86e8a7ccf013c2a78ecac7bb01f')
    return binary


def build_check(arms, base, status=None):
    binary = build_inputs()
    manifest = manifest_check(base)
    gate = (BUILD / 'vj_hsaco_gate').read_bytes()
    blocked = []
    for arm in arms:
        errors = [k + ' absent from binary' for k in FLAGS[arm] if k.encode() not in binary]
        files = []
        for stem in EXTRA[arm]:
            f = HS / (stem + '.hsaco')
            files.append(f)
            if f.name not in manifest:
                errors.append('missing ' + f.name)
            elif stem in SYMBOLS:
                symbol = SYMBOLS[stem].encode() + b'\0'
                for name, data in ((f.name, f.read_bytes()), ('vj_hsaco_gate', gate), ('vegajet', binary)):
                    if symbol not in data:
                        errors.append(f'{name} lacks {SYMBOLS[stem]}')
        if files and not errors:
            result = sp.run([sys.executable, '-IB', REPO / 'tools/vj_strict_gate.py', '--gate-bin-dir', BUILD, *files],
                            cwd=WORK, env={**os.environ, 'TMPDIR': str(WORK)}, timeout=120)
            if result.returncode:
                errors.append('strict gate refused')
        if errors:
            blocked.append(arm)
            if status is not None:
                status[arm] = 'build blocked'
        print(arm + ': ' + ('BLOCKED: ' + '; '.join(errors) if errors else 'PASS (offline build checks only)'), flush=True)
    need(not blocked, 'blocked before admission: ' + ', '.join(blocked))
    return manifest


def session(sock, rows, trail, guard, log_check):
    """One single-client stream. No socket hot-swap. Repeat the exact MRI/clean order."""
    samples = [[] for _ in CASES]
    peak = 0
    sock.settimeout(120)
    with sock.makefile('rb') as stream:
        def rpc(row, rep):
            req = row['_request']
            start = time.monotonic()
            sock.sendall((json.dumps(req) + '\n').encode())
            line = stream.readline(1024 * 1024)
            need(line.endswith(b'\n'), 'short/oversized RPC reply')
            reply = json.loads(line)
            print(json.dumps(dict(round=rep, tag=row['_tag'], request=req, response=reply,
                                  wall_s=time.monotonic()-start)), file=trail, flush=True)
            need(isinstance(reply, dict) and reply.get('ok') is True, f"{row['_tag']}: {str(reply)[:180]}")
            return reply

        try:
            info = rpc(rows[0], 0)
            need(info.get('loaded') is True and info.get('arch') == 'deepseek_v41' and
                 info.get('dspark_p_min_eval') is True and info.get('s3_ikey_mx4') == 1, 'bad ping/pack')
            log_check()
            for rep in range(1, ROUNDS + 1):
                for i, row in enumerate(rows[1:7]):
                    guard(row['_tag'])
                    r = rpc(row, rep)
                    validate(row, r)
                    log_check()
                    peak = max(peak, r['max_tmem_c'])
                    if not row['_request']['mri']:
                        samples[i//2].append(r['tok_s'])
        finally:
            need(rpc(rows[-1], 0).get('shutdown') is True, 'shutdown not acknowledged')
    return dict(samples=samples, peak=peak)


def scoreboard(rows, results, status, complete=False):
    baseline = [r['tok_s'] for r in rows[2:7:2]]
    peak = max(r['max_tmem_c'] for r in rows[1:7])
    lines = ['# Recipe E Q3 · TP3 · ctx 1,048,576 · M12', '',
             f'Clean decode tok/s (Δ vs run04); median of {ROUNDS} paired rounds per arm. MRI warm-ups excluded.', '',
             '| Arm | Prose64 | Code64 | Repeat128 | Geo Δ | SHA | Peak eval °C | Decision |',
             '|---|---:|---:|---:|---:|---|---:|---|',
             '| run04 | ' + ' | '.join(f'{v:.2f}' for v in baseline) + f' | — | reference | {peak:g} | certified |']
    winners = []
    for arm in FLAGS:
        if arm not in results:
            lines.append(f'| {arm} | — | — | — | — | — | — | {status.get(arm, "not run")} |')
            continue
        result = results[arm]
        medians = [statistics.median(s) for s in result['samples']]
        ratios = [v / b for v, b in zip(medians, baseline, strict=True)]
        geo = statistics.geometric_mean(ratios)
        cells = ' | '.join(f'{v:.2f} ({q-1:+.2%})' for v, q in zip(medians, ratios))
        verdict = 'hold'
        if not result.get('active', True):
            verdict = 'no rescue M3'
        elif min(ratios) >= 1 and geo >= 1.02:
            winners.append((geo, arm))
            verdict = 'candidate'
        lines.append(f"| {arm} | {cells} | {geo-1:+.2%} | exact | {result['peak']:g} | {verdict} |")
    lines += ['', '## Serving flags — recommendation only', '',
              'Require exact output on every warm and clean RPC, ≥2% geometric gain and no median regression.']
    if complete and winners and len(results) == len(FLAGS):
        arm = max(winners)[1]
        lines += [f'Best isolated candidate: **{arm}**. Confirm against a fresh control and the actual serving profile before deployment.',
                  'For the 1M Q3 profile only, replace the tested overrides with just:', '',
                  '```bash', 'flags+=(' + ' '.join(k + '=1' for k in FLAGS[arm]) + ')', '```']
    else:
        lines.append('**HOLD** — no automatic launcher change. No complete qualifying comparison.')
    lines += ['A combined DSpark + verify configuration is neither the baseline nor an isolated arm.',
              'Do not infer gains for stacked flags, other context sizes or FITQ. Unset unselected overrides (not `=0`).', '',
              '## Fresh loads (no per-RPC flag switching)', '']
    for arm, keys in FLAGS.items():
        lines.append(f"- **{arm}**: `{' '.join(k + '=1' for k in keys)}`")
    lines += ['', '## run04 output SHA-256', '']
    for name, ref in zip(CASES, rows[2:7:2]):
        lines.append(f"- {name}: `{ref['output_sha256']}`")
    return '\n'.join(lines) + '\n'


# Owner-only operations below. Offline paths never resolve the pack or sample the host.
def wait_remaining(stamp, boot, now_ns):
    parts = stamp.split()
    need(len(parts) == 2 and parts[0] == boot and parts[1].isdigit(), 'missing/stale/PENDING cooldown')
    age = now_ns - int(parts[1])
    need(age >= 0, 'future cooldown stamp')
    return max(0, COOLDOWN - age / 1e9)


def check_stop():
    need(not STOP, 'stop requested')


def kb(path, field):
    values = re.findall(r'^' + field + r':\s+(\d+) kB$', path.read_text(), re.M)
    need(len(values) == 1, 'missing ' + field)
    return int(values[0])


def health(pid=None, *, proc=Path('/proc'), pci=Path('/sys/bus/pci/devices'), run=RUN, devices=None):
    check_stop()
    for latch in ('HOLD', 'TRIPPED'):
        try:
            (run / latch).lstat()
        except FileNotFoundError:
            continue
        raise Refuse(latch)
    need(-1 <= time.time() - int((run / 'heartbeat').read_text()) <= 5, 'stale heartbeat')
    mem = proc / 'meminfo'
    need(kb(mem, 'SwapTotal') == kb(mem, 'SwapFree'), 'system swap in use')
    for p in (['self', str(pid)] if pid else ['self']):
        need(kb(proc / p / 'status', 'VmSwap') == 0, f'VmSwap: {p}')
    if not pid:
        need(kb(mem, 'MemAvailable') >= 40 * 1024**2, 'MemAvailable <40 GiB')
    for card in devices or cards():
        dev = pci / card
        hw, = [h for h in (dev / 'hwmon').iterdir() if (h / 'name').read_text().strip() == 'amdgpu']
        need((hw / 'temp3_label').read_text().strip().lower() in ('mem', 'hbm', 'memory'), card + ' HBM label')
        need(0 < int((hw / 'temp3_input').read_text()) < (72000 if pid else 65000), card + ' TMem')
        need(0 < int((hw / 'power1_cap').read_text()) <= 200000000, card + ' power cap')
        counts = (dev / 'ras/umc_err_count').read_text()
        for key in ('ue', 'de'):
            need(re.findall('^' + key + r':\s*(\S+)\s*$', counts, re.M) == ['0'], card + ' ' + key)


def owner(*args):
    check_stop()
    sp.run([OWNER, *args], check=True, timeout=20)
    check_stop()


@contextmanager
def cold_load(env):
    stamp = RUN / '.cold-end'
    env = {**env, **{k:os.environ[k] for k in CONFIG if k in os.environ}}
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    remaining = wait_remaining(stamp.read_text(), boot, time.monotonic_ns())
    if remaining:
        time.sleep(remaining)
    owner('preload')
    health()
    need(wait_remaining(stamp.read_text(), boot, time.monotonic_ns()) == 0, 'cooldown not elapsed')
    sp.run([ARMOR, '--arena-gib', '30.2'], env=env, check=True)
    try:
        health()
        check_stop()
        yield
        check_stop()
        health()
        owner('preload')
        sp.run([ARMOR, '--mark-end'], env=env, check=True)
    except BaseException:
        print('STOP: treat armor as PENDING; owner must confirm drain and cooldown. No retries.', file=sys.stderr)
        raise
    time.sleep(COOLDOWN)
    check_stop()


def run_arm(arm, path, cert, manifest):
    launch, rows, ref_log = cert
    base = objects(ref_log)
    env = environment(launch, arm, os.environ)
    env.update(TMPDIR=str(path), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    cmd = launch['command']
    path.mkdir(mode=0o700)
    (path / 'launch.json').write_text(json.dumps(dict(command=cmd, env={k: v for k, v in env.items()
        if k.startswith(('VJ_', 'VEGAJET_'))}), indent=2))
    log = path / 'server.log'
    with cold_load(env), log.open('xb') as output, (path / 'rpc_results.jsonl').open('x') as trail:
        start = time.monotonic()
        proc = sp.Popen(cmd, cwd=path, env=env, stdout=output, stderr=sp.STDOUT, start_new_session=True)
        try:
            last_sample = start
            while not (path / 'bench.sock').is_socket():
                check_stop()
                now = time.monotonic()
                need(proc.poll() is None and now-start < 420, f'{arm}: startup failed/timeout')
                if now-last_sample >= 2:
                    health(proc.pid)
                    last_sample = now
                time.sleep(.15)
            load_s = time.monotonic() - start
            print(f'{arm}: socket ready in {load_s:.2f}s', flush=True)
            health(proc.pid)
            activation(arm, log.read_text(), base, manifest)

            def admit(tag):
                owner('eval', tag)
                health(proc.pid)

            def check():
                health(proc.pid)
                grants(log.read_text())

            # A relative Unix socket pathname avoids Linux's 108-byte sun_path limit.
            with socket.socket(socket.AF_UNIX) as sock:
                old = Path.cwd()
                try:
                    os.chdir(path)
                    sock.settimeout(10)
                    sock.connect('bench.sock')
                finally:
                    os.chdir(old)
                result = session(sock, rows, trail, admit, check)
            need(proc.wait(timeout=45) == 0, 'nonzero bench exit')
            text = log.read_text()
            grants(text)
            clean = clean_blocks(text, ROUNDS)
            result['load_s'] = load_s
            if arm == 'rescue':
                counts = re.findall(r'prose root rescue: attempts=\d+ M3=(\d+)', '\n'.join(clean))
                result['clean_m3'] = sum(map(int, counts))
                result['active'] = result['clean_m3'] > 0
            if arm == 'engram':
                need('engram=batch-t0' in text, 'missing Engram batch route')
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)  # cooperative only, no terminate/kill escalation
                proc.wait(timeout=90)
    return result


def live(args, arms, cert):
    need(args.owner_ready and os.environ.get('GPUQ_CARDS') == '0,1,2', 'requires owner readiness and active TP3 lease')
    need(args.out and re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', args.out), 'need fresh --out NAME under WORK')
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1, signal.SIGHUP):
        signal.signal(sig, lambda n, _: STOP.append(n))
    os.umask(0o077)
    out = WORK / args.out
    out.mkdir(mode=0o700)
    results, status = {}, {}

    def publish(done=False):
        tmp = out / 'board.tmp'
        tmp.write_text(scoreboard(cert[1], results, status, done))
        tmp.replace(out / 'SCOREBOARD.md')

    publish()
    owner('preload')
    try:
        manifest = build_check(arms, objects(cert[2]), status)
    finally:
        publish()
    pack = Path(cert[0]['command'][2])
    need(all((pack / f).is_file() for f in ('pack.json', 'pack.idx')), 'missing Recipe E pack')
    for arm in arms:
        status[arm] = 'incomplete'
        publish()
        try:
            build_inputs()
            need(manifest_check(objects(cert[2])) == manifest, 'HSACO mutation during series')
            result = run_arm(arm, out / arm, cert, manifest)
            (out / arm / 'metrics.json').write_text(json.dumps(result, indent=2))
            results[arm] = result
        except BaseException:
            status[arm] = 'STOP / rejected'
            publish()
            raise
        publish()
    check_stop()
    publish(done=True)
    print(out / 'SCOREBOARD.md')


def self_test(cert):
    """Use certified bytes as fixtures, not a live socket, guard, process, pack or telemetry."""
    from contextlib import redirect_stderr
    from io import StringIO
    from unittest.mock import patch
    launch, rows, log = cert
    checks = 0

    def reject(fn, reason):
        nonlocal checks
        try:
            fn()
        except Refuse as exc:
            need(reason in str(exc), f'wrong refusal: {exc}')
            checks += 1
            return
        raise AssertionError('unsafe fixture accepted: ' + reason)

    dirty = dict.fromkeys((k for group in FLAGS.values() for k in group), '1')
    dirty.update(VJ_SOCKET_SKIP_THERMAL_TEST='1', VEGAJET_DS41_VERIFY='1', ARMOR_ALLOW_DESKTOP_PSI='1')
    for arm, keys in FLAGS.items():
        need(environment(launch, arm, dirty) == {**launch['env'], **dict.fromkeys(keys, '1')}, 'environment leak')
        witnesses = {f + '.hsaco': 'a'*64 for f in EXTRA[arm]}
        extra = ''.join(f'hsaco manifest ok: (fake/{f}, {digest})\n' * 3 for f, digest in witnesses.items())
        if arm == 'engram':
            extra = 'scale preload: resident bytes=128\n'
        activation(arm, log + extra, objects(log), witnesses)
        reject(lambda: activation(arm, log, objects(log), witnesses), 'preload' if arm == 'engram' else 'module')
    reject(lambda: grants(log.replace('rank 2 hybrid', 'rank 1 hybrid')), 'grant')
    reject(lambda: grants(log.replace('M=2..12', 'M=2..6')), 'grant')
    reject(lambda: grants(log + 'route=serial'), 'fallback')
    reject(lambda: clean_blocks(log + '[ds41-verify-mri]', 1), 'dirty clean')
    reject(lambda: clean_blocks(log.replace('gpu_wait_ms=', 'missing=', 1), 1), 'coverage')
    reject(lambda: grants(log.replace('head=fast', 'head=logits')), 'policy')
    reject(lambda: wait_remaining('PENDING', 'boot', 0), 'PENDING')
    reject(lambda: wait_remaining('boot 1', 'boot', 0), 'future')
    need(wait_remaining('boot 0', 'boot', 41_000_000_000) == 1 and
         wait_remaining('boot 0', 'boot', 42_000_000_000) == 0, 'cooldown boundary')

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def put(name, value):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(value))

        devices = ('mock0', 'mock1', 'mock2')
        def sample(pid=9):
            health(pid, proc=root, run=root, pci=root, devices=devices)

        mem = 'MemAvailable: 41943040 kB\nSwapTotal: 2 kB\nSwapFree: 2 kB\n'
        put('meminfo', mem)
        put('heartbeat', int(time.time()))
        for pid in ('self', '9'):
            put(pid + '/status', 'VmSwap: 0 kB\n')
        for card in devices:
            h = card + '/hwmon/hwmon0/'
            for k, v in dict(name='amdgpu', temp3_label='mem', temp3_input=64999, power1_cap=200000000).items():
                put(h + k, v)
            put(card + '/ras/umc_err_count', 'ue: 0\nde: 0\n')
        sample(None)
        sample()
        for path, value, why in [('meminfo', mem.replace('Free: 2', 'Free: 1'), 'system swap'),
                                 ('9/status', 'VmSwap: 1 kB', 'VmSwap'), ('heartbeat', 0, 'heartbeat'),
                                 (card + '/ras/umc_err_count', 'ue: 0\nde: 1', 'de'),
                                 (h + 'temp3_input', 72000, 'TMem'), (h + 'temp3_input', -1, 'TMem')]:
            old = (root / path).read_text()
            put(path, value)
            reject(sample, why)
            put(path, old)
        put(h + 'temp3_input', 71999)
        sample()
        reject(lambda: sample(None), 'TMem')
        put('HOLD', '')
        reject(sample, 'HOLD')

        def replay(poison=None, reason='', denied=False):
            client, peer = socket.socketpair()
            seen = []
            failures = []
            plan = rows[:1] + rows[1:7] * ROUNDS + rows[-1:]

            def worker():
                try:
                    with peer, peer.makefile('rb') as stream:
                        for line in stream:
                            req = json.loads(line)
                            i = len(seen)
                            seen.append(req)
                            ref = rows[-1] if req['cmd'] == 'shutdown' else plan[i]
                            need(req == ref['_request'], 'request/order changed')
                            reply = {k: v for k, v in ref.items() if not k.startswith('_')}
                            if poison and i == 2:
                                reply.update(poison)
                            peer.sendall((json.dumps(reply) + '\n').encode())
                            if req['cmd'] == 'shutdown':
                                break
                except Exception as exc:
                    failures.append(exc)

            t = threading.Thread(target=worker, daemon=True)
            t.start()
            with client, (root / 'trail').open('w') as trail:
                def run():
                    return session(client, rows, trail, lambda _: need(not denied, 'guard denied'), lambda: None)
                if reason:
                    reject(run, reason)
                else:
                    result = run()
            t.join(2)
            need(not failures and not t.is_alive(), f'mock failure: {failures}')
            need(seen[-1] == {'cmd': 'shutdown'} and len(seen) == (2 if denied else 4 if poison else len(plan)),
                 'shutdown or fail-stop order')
            if not reason:
                return result

        result = replay()
        need(result['samples'] == [[r['tok_s']]*ROUNDS for r in rows[2:7:2]], 'warm score leakage')
        replay(denied=True, reason='guard denied')
        for k, v, why in [('output_sha256', '0'*64, 'output_sha256'), ('completion_tokens', 63, 'completion_tokens'),
                          ('max_tmem_c', 72, 'TMem'), ('swapped', ['x'], 'swap'), ('tok_s', 500, 'timing'),
                          ('decode_ms', 0, 'decode_ms'), ('mri_lines', ['dirty'], 'instrumented')]:
            replay({k: v}, why)
        fast = dict(samples=[[v * 1.05 for v in group] for group in result['samples']], peak=58)
        scores = dict(dspark=fast, rescue=dict(fast, active=False), verify=result, engram=result)
        need('**HOLD**' in scoreboard(rows, scores, {}), 'promoted incomplete run')
        board = scoreboard(rows, scores, {}, True)
        need('**dspark**' in board and 'no rescue M3' in board and '+5.00%' in board, 'bad recommendation')
        fast['samples'][1] = [130]*ROUNDS
        need('**HOLD**' in scoreboard(rows, scores, {}, True), 'promoted regression')

    # Mock both sides of armor, including timestamps. Never mark a failed session clean.
    for fail in (False, True):
        with patch.object(Path, 'read_text', side_effect=['boot', 'boot 0', 'boot 0']), \
             patch.object(time, 'monotonic_ns', return_value=42_000_000_000), patch.object(time, 'sleep') as sleep, \
             patch.dict(globals(), owner=lambda *_: None, health=lambda: None), patch.object(sp, 'run') as command, \
             redirect_stderr(StringIO()) as warnings:
            try:
                with cold_load({}):
                    if fail:
                        raise Refuse('simulated drain failure')
            except Refuse as exc:
                need(fail and str(exc) == 'simulated drain failure', str(exc))
            need(('PENDING' in warnings.getvalue()) == fail, 'missing drain warning')
            calls = [c.args[0][1:] for c in command.call_args_list]
            need(calls == [['--arena-gib', '30.2']] + ([] if fail else [['--mark-end']]), 'unsafe armor order')
            need(not sleep.called if fail else sleep.call_args.args == (42,), 'bad post-drain cooldown')
    print(f'PASS --self-test: CPU only; pinned run04, Unix mock, 4 isolated arms, {checks} refusals, '
          'drain/cooldown and recommendation checks. No live measurements.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--plan', action='store_true', help='offline Markdown scoreboard (default)')
    modes.add_argument('--self-test', action='store_true', help='offline fixture and Unix socket tests')
    modes.add_argument('--check-build', action='store_true', help='CPU-only binary, manifest and added HSACO checks')
    modes.add_argument('--live', action='store_true', help='owner only; requires existing guarded TP3 lease')
    parser.add_argument('--owner-ready', action='store_true', help='attest workers paused, continuous guard, verified pack and immutable gated build')
    parser.add_argument('--out', help='live only: new directory name in WORK')
    parser.add_argument('--arm', choices=FLAGS, action='append', help='select for --check-build or --live; repeatable, default all')
    args = parser.parse_args()
    if not args.live and (args.owner_ready or args.out):
        parser.error('--out and --owner-ready are live only')
    if args.arm and not (args.live or args.check_build):
        parser.error('--arm requires --check-build or --live')
    arms = args.arm or list(FLAGS)
    need(len(arms) == len(set(arms)), 'duplicate cold load')
    cert = certificate()
    if args.live or args.check_build:
        WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.self_test:
        self_test(cert)
    elif args.check_build:
        build_check(arms, objects(cert[2]))
    elif args.live:
        live(args, arms, cert)
    else:
        print(scoreboard(cert[1], {}, {}), end='')


if __name__ == '__main__':
    try:
        main()
    except (Refuse, OSError, sp.SubprocessError, ValueError, KeyError) as exc:
        sys.exit(f'REFUSE: {exc}')
