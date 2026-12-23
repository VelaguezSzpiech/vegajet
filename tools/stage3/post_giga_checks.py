#!/usr/bin/env -S python3 -IB
"""Fail-closed checks for the post-GIGA wrapper. No arguments: in-lease guard."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'mri'))
from vj_paths import ARMOR, RUN, MODELS, REPO, STAGE3 as WORK, cards as card_ids

PACK = MODELS / 'v4.1-flash-1214-giga-fitq'
QUEUE = 'gpuq'


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def absent(path):
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    return False


def pack(path):
    marker = path / 'PACK_VERIFIED'  # A zero-byte marker is valid.
    need(not path.is_symlink() and not marker.is_symlink() and marker.is_file(), f'need regular {marker}')
    need(absent(path / 'pack.resume'), 'incomplete GIGA conversion')
    for name in ('pack.json', 'pack.idx', 'pack-0000.vjdata', 'inputs.sha256', 'dspark_shortlist_32k.bin'):
        p = path / name
        need(not p.is_symlink() and p.is_file() and p.stat().st_size > 0 and
             p.stat().st_mtime_ns <= marker.stat().st_mtime_ns, f'missing or changed since verification: {p}')


def heartbeat():
    for latch in ('HOLD', 'TRIPPED'):
        need(absent(RUN / latch), f'owner intervention required: {latch}')
    need(-1 <= time.time() - int((RUN / 'heartbeat').read_text()) <= 5, 'stale guard heartbeat')


def status(base, model):
    u = urlsplit(base)
    need(u.scheme == 'http' and u.hostname in ('127.0.0.1', '::1') and u.path == '/v1', 'loopback only')
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=10)
    try:
        conn.request('GET', '/v1/status')
        resp = conn.getresponse()
        need(resp.status == 200, f'status HTTP {resp.status}')
        s = json.loads(resp.read(65536))
    finally:
        conn.close()
    need(s['engine'] == 'VegaJet' and s['model'] == model and s['pack_name'] == PACK.name,
         'wrong resident model or pack')
    need(s.get('ready', True) is True and s['in_flight'] == 0 and s['tp_ranks'] == 3 and s['flags']['ds41_chat'] is True and
         s['flags']['parse_reasoning'] is True, 'busy or incompatible TP3 chat server')
    need(len(s['cards']) == 3 and {c['bdf'].lower() for c in s['cards']} == set(card_ids()), 'missing MI50 telemetry')
    for c in s['cards']:
        need(0 < c['temp_mem_c'] < 75 and 0 < c['power_w'] < 200, 'unsafe telemetry: ' + c['bdf'])
    return {k: s[k] for k in ('ctx_max', 'flags', 'total_requests', 'uptime_s', 'loop_guard_stops')}


def eval_gate(phase, base, model, filename):
    heartbeat()
    current = status(base, model)
    if phase == 'before':
        with open(filename, 'x') as f:
            json.dump(current, f)
    else:
        old = json.loads(Path(filename).read_bytes())
        need(current['uptime_s'] >= old['uptime_s'], 'server restarted')
        old['uptime_s'] = current['uptime_s']
        old['total_requests'] += 50
        need(old == current, 'profile drift, loop stop, restart or concurrent inference; discard report')


def reports(paths):
    need(len(paths) == 3, 'expected D, E, GIGA reports')
    judge = hashlib.sha256((HERE / 'eval50_openai.py').read_bytes()).hexdigest()
    # The table reader separately rejects mixed judge revisions.
    original = 'fcbf819b6ca2f99f2d4f2d031fb3bf4f4ef34ddfd3f5ef1ea7cc90ec2437339f'
    for label, p in zip(('D', 'E', 'GIGA'), map(Path, paths)):
        need(p.is_file() and 0 < p.stat().st_size < 1 << 20, f'invalid report: {p}')
        r = json.loads(p.read_bytes())
        need(r['recipe'] == label and r['judge_sha256'] in (judge, original) and r['transport'] == 'http' and
             r['suite_sha256'] == '5ac18c206bf95c9c5b6e0abeaff3ccc05b26d998553205d11f365991cb1ef20a',
             f'need original-suite HTTP {label} report: {p}')


def check_armor():
    need(hashlib.sha256(ARMOR.read_bytes()).hexdigest() ==
         '9751df4fe60bb2d193709516bd2e6345bf08adcf03859c3521bc61e067fa742d', 'review changed armor')


def ready():
    heartbeat()
    check_armor()
    if not (WORK / 'preKD').exists() and not (WORK / '.repack/pack.resume').exists() and not (WORK / '.repack/converted.json').exists():
        need(shutil.disk_usage(WORK).free >= 192 * (1 << 30), 'fresh repack requires >=192 GiB free under WORK')
    env = os.environ
    if 'FITQ_RESUME_PACKER' in env or 'FITQ_RESUME_SHA256' in env:
        exe = REPO / 'build-fitq-gpu/vj_fp8_pack'
        need(env.get('FITQ_RESUME_PACKER') == str(exe) and os.access(exe, os.X_OK) and
             hashlib.sha256(exe.read_bytes()).hexdigest() == env.get('FITQ_RESUME_SHA256'),
             'need approved production FITQ_RESUME_PACKER and matching FITQ_RESUME_SHA256')


def receipt(ticket):
    need(re.fullmatch(r'\.admission\.[a-zA-Z0-9]{8}', ticket), 'bad admission ticket')
    path = WORK / ticket
    need(not path.is_symlink() and path.is_dir() and not (path / 'admitted').is_symlink(), 'invalid receipt path')
    return path / 'admitted'


def lease_guard():
    # The runner calls GUARD inside its own fresh lease, before starting GPU code.
    env = os.environ
    cards = env['POST_GIGA_CARDS']
    proof = receipt(env['POST_GIGA_TICKET'])
    need(absent(proof) and env['GIGA_FITQ'] == str(PACK), 'stale ticket or wrong pack')
    need(cards in ('1', '0,1,2') and env['GPUQ_TOKEN'].strip() and
         env['GPUQ_CARDS'] == env['ROCR_VISIBLE_DEVICES'] == cards, 'missing or wrong GPU lease')
    need(env['VJ_ALLOW_GPU'] == env['GIGA_CERTIFIED'] == env['OWNER_READY'] == '1', 'missing admission')
    for key in ('HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'):
        need(env.get(key, '') in (('', '0', '1') if cards == '1' else ('', cards)), 'wrong ' + key)
    ready()
    pack(PACK)
    subprocess.run([QUEUE, 'verify'], check=True, timeout=20, stdout=subprocess.DEVNULL)
    subprocess.run([env['POST_GIGA_GUARD']], check=True, timeout=20)
    heartbeat()
    subprocess.run(['/bin/bash', ARMOR, '--arena-gib', '30.2'], check=True)
    heartbeat()
    with proof.open('x') as f:
        f.write(cards)


def drained(ticket, cards):
    # Never clear PENDING in an error trap or for a host-only repack finish.
    need(cards in ('1', '0,1,2') and receipt(ticket).read_text() == cards, 'no admission receipt')
    heartbeat()
    check_armor()
    need((RUN / '.cold-end').read_text().strip() == 'PENDING', 'unexpected armor state')
    subprocess.run(['/bin/bash', ARMOR, '--mark-end'], check=True)


def main(args):
    if not args:
        lease_guard()
    elif args == ['pack']:
        pack(PACK)
    elif args == ['ready']:
        ready()
    elif args[0] == 'reports':
        reports(args[1:])
    elif args[0] in ('before', 'after'):
        eval_gate(*args)
    elif args[0] == 'drained':
        drained(*args[1:])
    else:
        raise ValueError('unknown gate')


if __name__ == '__main__':
    try:
        main(sys.argv[1:])
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError, http.client.HTTPException) as e:
        sys.exit(f'STOP: {e}')
