#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Integration checks with synthetic ranks through actual Python and C++ pipe owners."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

from independent import IndependentPipe, FIRST
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'determinism' / 'cancel'))
from strict import read_trace

BASE = Path(os.environ['DEV_BULK']).resolve() / 'builds' / 'hy41'
HERE = Path(__file__).resolve().parent


def need(ok, what):
    if not ok:
        raise ValueError(what)


def oracle(last, n, budget):
    out = []
    for pos in range(n - 1, n - 1 + budget):
        last = last if last in (120000, 120025) else (last + 3 + pos) % 110000
        out.append(last)
        if last in (120000, 120025):
            break
    return out


@contextmanager
def process(driver, width, log, expected=0):
    a, b = os.pipe()
    c, d = os.pipe()
    with log.open('xb') as f, log.with_suffix('.err').open('xb') as errors:
        p = subprocess.Popen([driver, str(width), f'{a}:{d}'], pass_fds=(a, d),
                             stdin=subprocess.DEVNULL, stdout=f, stderr=errors,
                             env=dict(os.environ, HY41_TRACE_COMMITTED='2', HY41_RESET_FAR_PADDING='1'))
        os.close(a)
        os.close(d)
        send = os.fdopen(b, 'wb', 0)
        receive = os.fdopen(c, 'rb', 0)
        try:
            yield p, send, receive
        finally:
            send.close()
            try:
                p.wait(8)
            except subprocess.TimeoutExpired:
                p.terminate()
                p.wait(8)
                raise
            finally:
                receive.close()
            need(p.returncode == expected, (log, p.returncode))
    need(log.open().readline() == 'CPU_FIXTURE synthetic ranks and addresses only\n', 'wrong driver')


def ask(pipe, n, budget, last, pause=0, stop=None, gate=None):
    ids = [pause] + [119999 if n == 258048 else 17] * (n - 2) + [last]
    if gate:
        gate.wait(8)
    timing = {}
    progress = 0
    tokens = []
    reason = None
    gen = pipe.ask(ids, budget, False, ' off', timings=timing)
    try:
        for pieces in gen:
            kind = pieces[0]
            if kind == 'READ':
                progress += 128
                need(int(pieces[2]) == min(progress, n), pieces)
                if stop == 'read':
                    break
            if kind == 'TOK':
                tokens.append(int(pieces[2]))
                if stop == 'decode' and len(tokens) == 3:
                    break
            if kind == 'END':
                reason = pieces[2]
    finally:
        gen.close()
    expected = oracle(last, n, budget)
    if stop:
        need(tokens == expected[:len(tokens)] and reason is None, timing)
    else:
        need(progress >= n and tokens == expected, (n, budget, last, tokens[:3]))
        need(reason == ('stop' if last in (120000, 120025) else 'length'), reason)
    return int(timing['native_request']), (n, budget, last, stop)


def exercise(driver, out, width):
    log = out / f'wave-{width}.log'
    with process(driver, width, log) as (p, sender, reader):
        pipe = IndependentPipe(width, 0)
        pipe.attach(p, sender, reader)
        until = time.monotonic() + 8
        while not pipe.context and p.poll() is None and time.monotonic() < until:
            time.sleep(.005)
        need(pipe.context == 262144, 'startup')
        made = {}

        def wave(budget, jobs, deep=False):
            gate = threading.Barrier(jobs)
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                batch = [pool.submit(ask, pipe, 258048 if deep else 2049 + 103 * m, budget,
                                     100 + budget + m, 98764 if budget <= 24 else 0,
                                     gate=gate) for m in range(jobs)]
                for future in batch:
                    key, spec = future.result(timeout=90)
                    made[key] = spec

        wave(12, width + 2)
        wave(24, width)
        wave(512, width)
        wave(4096, width, True)
        for last in (120025, 120000):
            key, spec = ask(pipe, 2049, 12, last)
            made[key] = spec
        for stop in ('read', 'decode'):
            key, spec = ask(pipe, 32768 if stop == 'read' else 2053, 512, 81,
                            98765 if stop == 'read' else 98764, stop)
            made[key] = spec
        wave(12, width)
        need(pipe.inflight() == 0 and not pipe.gone.is_set(), 'unclean active pipe')
        sender.close()
        pipe._listener.join(8)
        need(pipe.gone.is_set(), 'listener failed to drain')
    need(re.fullmatch(r'CPU_FIXTURE zero_checked=[1-9]\d* copies_checked=[1-9]\d*\n',
                      log.with_suffix('.err').read_text()) is not None, 'incomplete copy proof')
    return audit(log, width, made)


def audit(log, width, made):
    # This is an independent CPU fixture oracle. It may inspect synthetic
    # ranks. No result or interval here is a target measurement.
    lines = defaultdict(list)
    tracks = {}
    gen = [0] * width
    owned = {}
    counts = Counter()
    coverage = Counter()
    stamp = epoch = moves = total = 0
    current = []
    drained = False
    for line in log.read_text().splitlines(keepends=True)[1:]:
        need(not drained, 'trailing evidence')
        if line.startswith('HY41V2 '):
            key = int(line.split()[2].removeprefix('case=ask-'))
            need(key in tracks, 'orphan trace')
            lines[key].append(line)
            continue
        banner, kind, *args = line.split()
        need(banner == 'HY41SLOT', line[:60])
        q = dict(item.split('=', 1) for item in args)
        need(len(q) == len(args), 'duplicate receipt field')
        if kind == 'STEP':
            need(stamp <= int(q['begin_ns']) < int(q['end_ns']) and int(q['epoch']) == epoch + 1,
                 'noncausal pass')
            stamp, epoch = int(q['end_ns']), int(q['epoch'])
            current = [tuple(map(int, row.split(':'))) for row in q['rows'].split(',')]
            need(0 < len(current) == int(q['count']) <= width, 'pass width')
            need([x[2] for x in current] == sorted(owned), 'unexpected physical holes')
            for key, generation, slot, pos in current:
                need(owned[slot] == key and generation == gen[slot] and
                     pos == made[key][0] + counts[key] - 1, 'stale or shifted step')
            coverage[len(current)] += 1
            if len(current) == width and len({made[k][1] for k, _, _, _ in current}) == 1:
                coverage[f'full-{made[current[0][0]][1]}'] += 1
            continue
        need(stamp <= int(q['ns']), 'clock moved backwards')
        stamp = int(q['ns'])
        if kind == 'READY':
            need(not tracks and int(q['capacity']) == width and int(q['context']) == 262144, 'wrong READY')
            continue
        if kind == 'DRAIN':
            need(not owned and all(t['ended'] for t in tracks.values()), 'not drained')
            drained = True
            continue
        key = int(q['id'])
        slot = int(q['slot'])
        generation = int(q['gen'])
        if kind == 'ACCEPT':
            need(key in made and key == FIRST + len(tracks) and generation == 0 and slot == 4,
                 'private sequence')
            tracks[key] = dict(start=False, ended=False, read=0)
        t = tracks[key]
        n, budget, last, stop = made[key]
        need(not t['ended'], 'post-terminal traffic')
        if kind in ('LOAD', 'MOVE'):
            need(int(q['epoch']) == epoch + 1 and 0 <= slot < width and slot not in owned and
                 gen[slot] + 1 == generation, 'home reuse')
            if kind == 'MOVE':
                need(t['start'] and owned[0] == key and int(q['from_gen']) == gen[0], 'bad move')
                del owned[0]
                moves += 1
            else:
                need(not t['start'] and 0 not in owned and n == int(q['prompt']) and
                     budget == int(q['budget']), 'reader over live cache')
            gen[slot] += 1
            owned[slot] = key
            epoch += 1
        if kind != 'ACCEPT':
            need(gen[slot] == generation and owned[slot] == key, 'bad current generation')
        if kind == 'READ':
            need(not t['start'] and int(q['done']) == min(n, t['read'] + 128) and int(q['total']) == n,
                 'wrong frontier')
            t['read'] = int(q['done'])
        if kind == 'START':
            need(not t['start'] and t['read'] == n, 'incomplete startup')
            t['start'] = True
        if kind == 'TOK':
            row, pos = int(q['row']), int(q['at'])
            need(t['start'] and int(q['epoch']) == epoch and
                 current[row] == (key, generation, slot, pos - 1) and pos == n + counts[key],
                 'invalid row ownership')
            counts[key] += 1
            total += 1
        if kind == 'END':
            t['ended'] = True
            del owned[slot]
            need(int(q['rounds']) == max(0, counts[key] - 1), 'round count')
            need(q['reason'] == ('cancelled' if stop else 'stop' if last in (120025, 120000)
                                 else 'length'), 'native stop')
        need(counts[key] == int(q['count']), 'inconsistent commit count')
    need(drained and set(tracks) == set(made) == set(lines), 'missing completion')
    for key, (n, budget, last, stop) in made.items():
        name = f'ask-{key}'
        record = read_trace(lines[key], prefill=True, cancelled=True)[name]
        order = [row['id'] for row in record['rows']]
        all_expected = oracle(last, n, budget)
        need(order == all_expected[:counts[key]] and len(order) == counts[key], 'token replay mismatch')
        if stop == 'read':
            need(not order and record['cancel']['phase'] == 'reader' and
                 record['cancel']['at'] == tracks[key]['read'], 'missing reader cancellation')
        elif stop == 'decode':
            need(3 <= len(order) < budget, 'missing decode cancellation')
        else:
            need(order == all_expected, 'unmarked truncation')
    need(moves > 0 and all(coverage[f'full-{k}'] for k in (12, 24, 512, 4096)), 'missing overlap')
    return dict(width=width, jobs=len(made), commits=total, moves=moves, generations=gen,
                widths={str(k): v for k, v in coverage.items()}, prompt_max=258048, reserve=4096,
                log_sha256=hashlib.sha256(log.read_bytes()).hexdigest())


def controls(driver, out):
    line = lambda key: f'GEN {key} 12 0 120025,120000 2049 '.encode() + b'9 ' * 2049 + b'off\n'
    bad = [b'STOP 100000000000\n', line(FIRST + 1), line(FIRST)[:-2], line(FIRST).replace(b'0 1200', b'1 1200'),
           line(FIRST).replace(b'off\n', b'live\n'), b'BAD 1\n', line(FIRST) + line(FIRST)]
    for i, body in enumerate(bad):
        with process(driver, 2, out / f'bad-{i}.log', 3) as (_, sender, reader):
            need(reader.readline() == b'READY 262144 2\n', 'unexpected private READY')
            with memoryview(body) as view:
                at = 0
                while at < len(view):
                    at += sender.write(view[at:])
    denied = [line(FIRST).replace(b' 12 ', b' 13 '),
              line(FIRST + 1).replace(b'120025,120000', b'120000,120025'),
              line(FIRST + 2).replace(b'2049 9 ', b'2049 120832 '),
              line(FIRST + 3).replace(b'2049 9 ', b'2048 '),
              f'GEN {FIRST+4} 12 0 120025,120000 258049 '.encode() + b'9 ' * 258049 + b'off\n']
    with process(driver, 4, out / 'denied.log') as (_, sender, reader):
        need(reader.readline() == b'READY 262144 4\n', 'unexpected private READY')
        for i, body in enumerate(denied):
            at = 0
            while at < len(body):
                at += sender.write(body[at:])
            need(reader.readline() == f'END {FIRST+i} rejected 0 0 0 0.000000\n'.encode(), 'false admission')
    # STOP for a queued ID must retire it exactly once even when the pipe
    # also contains another generation. Complete a genuine EOS first.
    with process(driver, 2, out / 'queued.log') as (_, sender, reader):
        need(reader.readline() == b'READY 262144 2\n', 'queued controls')
        first = line(FIRST).replace(b'9 off\n', b'120025 off\n')
        body = first + line(FIRST + 1) + f'STOP {FIRST+1}\nSTOP {FIRST+1}\n'.encode()
        sent = 0
        while sent < len(body):
            sent += sender.write(body[sent:])
        ended = {}
        while len(ended) < 2:
            parts = reader.readline().decode().strip().split()
            need(parts, 'queued EOF')
            key = int(parts[1])
            if key == FIRST + 1:
                need(parts == ['END', str(key), 'cancelled', '0', '0', '0', '0.000000'],
                     'queued cancellation escaped')
            if parts[0] == 'END':
                need(key not in ended, 'duplicate terminal')
                ended[key] = parts[2]
        need(ended == {FIRST: 'stop', FIRST+1: 'cancelled'}, 'missing early cancellation')
        sender.write(f'STOP {FIRST}\n'.encode())
    need(f'case=ask-{FIRST+1}' not in (out / 'queued.log').read_text(), 'cancelled queue entered reader')
    with process(driver, 4, out / 'drain.log') as (_, sender, reader):
        need(reader.readline() == b'READY 262144 4\n', 'drain controls')
        body = line(FIRST).replace(b'2049 9 ', b'2049 98765 ')
        sent = 0
        while sent < len(body):
            sent += sender.write(body[sent:])
        need(reader.readline().startswith(b'READ '), 'no active reader')
        sender.close()
    drain = (out / 'drain.log').read_text()
    need(' reason=cancelled ' in drain and drain.splitlines()[-1].startswith('HY41SLOT DRAIN '),
         'unclean active EOF')
    return dict(malformed=len(bad), denied=len(denied), queued_stop=True, active_eof=True)


if __name__ == '__main__':
    driver, out = map(Path, sys.argv[1:])
    need(BASE in out.resolve().parents and BASE in driver.resolve().parents, 'unexpected CPU artifact location')
    out.mkdir(mode=0o700)
    doc = dict(cpu_fixture=True, hardware=False, certified=False, controls=controls(driver, out),
               waves=[exercise(driver, out, width) for width in (2, 4)])
    (out / 'result.json').write_text(json.dumps(doc, sort_keys=True, indent=2) + '\n')
    print('PASS CPU-only private loop', json.dumps(doc, sort_keys=True))
