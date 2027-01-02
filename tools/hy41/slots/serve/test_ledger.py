#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Retained fixture replay and redigested private lifecycle fault injections."""
from dataclasses import replace
from copy import deepcopy
import hashlib
from itertools import chain, repeat
import json
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch

import ledger
import test_driver as driver

need = ledger.need
FIRST = ledger.FIRST


def prompt(spec):
    n, budget, last, stop = spec
    seed = 98765 if stop == 'read' else 98764 if stop == 'decode' or (
        budget <= 24 and last not in ledger.STOP) else 0
    return chain((seed,), repeat(119999 if n == 258048 else 17, n - 2), (last,))


def arena_checks(width):
    """Admission unit test only. Never return an inferred hardware result."""
    header = [f'PRIVATE_MODE slots={width} replicated={int(width == 2)} '
              'draft_loaded=1 speculation=0 serving=1\n',
              *ledger.startup(width), f'HY41SLOT READY capacity={width} context=262144 ns=42\n']
    checks = 0

    def parse(lines):
        state = ledger.Ledger({FIRST: ledger.Request([], 12)}, width, False, None)
        for line in lines:
            state.feed(line)
        need(state.ready and not state.admission, 'incomplete startup')
        return state

    def reject(lines):
        nonlocal checks
        try:
            parse(lines)
        except ValueError:
            checks += 1
        else:
            raise AssertionError('arena mutant accepted')

    parse(header)
    for i, line in enumerate(header):
        reject(header[:i]+header[i+1:])
        reject(header[:i]+[line]+header[i:])
        if i:
            reject(header[:i-1]+[line, header[i-1]]+header[i+1:])
    for before, after in (('serving=1', 'serving=0'), ('speculation=0', 'speculation=1'),
                          ('reserve=209715200', 'reserve=0'), ('Q8_0 only', 'BF16'),
                          ('477 + 477', '477 + 478')):
        reject([x.replace(before, after) for x in header])
    reject(header + ['address check: 81 launches PASS\n'])
    reject(header + ['STRIPED_RELEASE count=36\n'])
    if width == 4:
        for before, after in (('owner=0', 'owner=1'), ('bytes=154497024', 'bytes=154497025'),
                              ('public=1853964288', 'public=0')):
            reject([x.replace(before, after) for x in header])
    return checks


def replay(log, width, made):
    # The independent test_driver oracle takes original pre-dispatch vectors
    # and accepted IDs directly from the Python side.
    def requests():
        return {key: ledger.Request(prompt(spec), spec[1], 'cancelled' if spec[3] else 'complete')
                for key, spec in made.items()}

    def malroute():
        # A small prefix of the *actual* multi-client interaction, including
        # the first slot-zero relocation. An incomplete suffix cannot be the
        # reason a mutation fails. The changed event itself must be rejected.
        prefix = []
        with log.open() as f:
            for line in f:
                prefix.append(line)
                need(len(prefix) < 8192, 'missing bounded transfer')
                if line.startswith('HY41SLOT MOVE '):
                    break
        rejected = 0
        state = ledger.Ledger(requests(), width, True, None)
        i1 = next(i for i, line in enumerate(prefix)
                  if line.startswith('HY41SLOT STEP ') and ' count=2 ' in line)
        i2 = next(i for i in range(i1, len(prefix)) if prefix[i].startswith('HY41V2 ROW '))
        i3 = next(i for i in range(i2, len(prefix)) if prefix[i].startswith('HY41SLOT TOK '))
        top, rows = prefix[i1].rstrip().split(' rows=')
        a, b = rows.split(',')
        first_id, second_id = a.split(':')[0], b.split(':')[0]
        mutations = {i1: [f'{top} rows={b},{a}\n', f'{top} rows={a},{a}\n',
                          f'{top.replace(" count=2", " count=1")} rows={b}\n'],
                     i2: [prefix[i2].replace('ask-'+first_id, 'ask-'+second_id)],
                     i3: [prefix[i3].replace('id='+first_id, 'id='+second_id)],
                     len(prefix)-1: [re.sub(pattern, replacement, prefix[-1]) for pattern, replacement in
                         ((r'from_gen=\d+', 'from_gen=0'), (r' gen=\d+', ' gen=0'),
                          (r' slot=\d+', ' slot=0'), (r' id=\d+', ' id=100000000099'))]}
        for i, line in enumerate(prefix):
            for fault in mutations.get(i, []):
                need(line != fault, 'bad routing mutation anchor')
                shadow = ledger.Ledger(requests(), width, True, None)
                for original in prefix[:i]:
                    shadow.feed(original)
                try:
                    shadow.feed(fault)
                except ValueError:
                    rejected += 1
                else:
                    raise AssertionError('misrouted event accepted')
            state.feed(line)
        return rejected

    def check(key, record):
        n, budget, last, stop = made[key]
        target = driver.oracle(last, n, budget)
        ids = [row['id'] for row in record['rows']]
        need(ids == target[:len(ids)] and (stop or len(ids) == len(target)), 'wrong control IDs')
        if not stop:
            need(record['reader']['id'] == target[0], 'wrong reader ID')
        if stop == 'read':
            need(not ids and record['cancel']['phase'] == 'reader', 'wrong reader stop')

    with log.open('rb') as f:
        result = ledger.read_ledger(f, requests(), width, allow_fixture=True, on_trace=check)
    need(not result['certified'] and not result['all_exact'] and
         len(result['requests']) == len(made) and result['cpu_fixture'], 'invalid fixture classification')
    need(sum(t['moves'] for t in result['requests'].values()) > 0, 'missing relocation')
    for budget in (12, 24, 512, 4096):
        group = [run for run in result['common_runs'] if all(made[key][1] == budget for key in run['ids'])]
        need(group and all(g['steps'] > 0 and g['first_ns'] <= g['last_ns']
                           and g['aggregate_tps'] is None for g in group), 'missing real common pass')
        if budget == 4096:
            need(max(g['steps'] for g in group) >= 4000, 'abbreviated full-depth test')
    for key, spec in made.items():
        one = result['requests'][str(key)]
        need(one['accepted_ns'] <= one['load_ns'] <= one['end_ns'] and one['decode_tps'] is None,
             'noncausal fixture timing')
        if not spec[3]:
            need(one['last_read_ns'] <= one['start_ns'] <= one['first_ns'] <= one['last_ns'] <= one['end_ns'],
                 'invalid launch order')
    result['fixture_routing_negatives'] = malroute()
    return result


def short_wave(exe, out):
    with driver.process(exe, 2, out / 'short.log') as (p, sender, reader):
        pipe = driver.IndependentPipe(2, 0)
        pipe.attach(p, sender, reader)
        until = time.monotonic() + 4
        while not pipe.context and time.monotonic() < until:
            time.sleep(.005)
        made = dict([driver.ask(pipe, 2049, 12, 51, 98764)])
        sender.close()
        pipe._listener.join(4)
    lines = (out / 'short.log').read_text().splitlines(keepends=True)
    spec = made[FIRST]
    single = ledger.Request(list(prompt(spec)), 12, 'length')
    # Source the control independently of the ledger's extraction.
    ref = ledger.strict.read_trace(lines)[f'ask-{FIRST}']
    single = replace(single, reference=ref)
    kwargs = dict(expected={FIRST: single}, width=2, allow_fixture=True)
    need(ledger.read_ledger(lines, **kwargs)['all_exact'], 'missing exact parity')
    rejected = 0

    def reject(seq, options=kwargs):
        nonlocal rejected
        try:
            ledger.read_ledger(seq, **options)
        except ValueError:
            rejected += 1
        else:
            raise AssertionError('mutant accepted')

    def at(prefix):
        return next(i for i, line in enumerate(lines) if line.startswith(prefix))

    for name in ('READY', 'ACCEPT', 'LOAD', 'READ', 'START', 'STEP', 'TOK', 'END', 'DRAIN'):
        i = at('HY41SLOT '+name+' ')
        reject(lines[:i] + lines[i+1:])
        reject(lines[:i+1] + lines[i:])
        reject(lines[:i] + [lines[i][:-1]] + lines[i+1:])
    for name in ('BEGIN', 'READER', 'ROW', 'TILE', 'SELECT', 'END'):
        i = at('HY41V2 '+name+' ')
        reject(lines[:i] + lines[i+1:])
        reject(lines[:i+1] + lines[i:])
    for prefix, before, replacement in (
        ('HY41SLOT STEP ', 'count=1 ', 'count=2 '),
        ('HY41SLOT STEP ', ':1:1:2048', ':1:1:2049'),
        ('HY41SLOT STEP ', ':1:1:2048', ':2:1:2048'),
        ('HY41SLOT STEP ', ':1:1:2048', ':1:0:2048'),
        ('HY41SLOT STEP ', 'epoch=2 ', 'epoch=5 '),
        ('HY41SLOT READ ', 'done=128 ', 'done=256 '),
        ('HY41SLOT LOAD ', 'prompt=2049 ', 'prompt=2050 '),
        ('HY41SLOT LOAD ', 'gen=1 ', 'gen=2 '),
        ('HY41SLOT START ', 'count=0 ', 'count=1 '),
        ('HY41SLOT TOK ', ' row=0 ', ' row=1 '),
        ('HY41SLOT TOK ', ' at=2049 ', ' at=2050 '),
        ('HY41SLOT END ', ' rounds=11 ', ' rounds=10 '),
        ('HY41SLOT END ', ' reason=length ', ' reason=stop '),
        ('HY41V2 BEGIN ', 'reset=1 ', 'reset=0 '),
        ('HY41V2 BEGIN ', 'kv=8 ', 'kv=5 '),
        ('HY41V2 BEGIN ', 'kv=8 ', 'kv=08 '),
        ('HY41V2 TILE ', ' rank=0 ', ' rank=00 '),
        ('HY41V2 SELECT ', ' ids=0,', ' ids=00,'),
        ('HY41V2 ROW ', ' r0=3f800000:', ' r0=3f800000:0'),
        ('HY41V2 READER ', 'r0=3f800000', 'r0=3f800001'),
        ('HY41V2 ROW ', 'r0=3f800000', 'r0=3f800001'),
        ('HY41V2 ROW ', 'r0=3f800000', 'r0=7fc00000'),
        ('HY41V2 ROW ', 'r0=3f800000', 'r0=bf800000'),
        ('HY41V2 END ', 'offered=0 ', 'offered=1 '),
    ):
        i = at(prefix)
        need(before in lines[i], 'missing mutation anchor')
        reject(lines[:i] + [lines[i].replace(before, replacement)] + lines[i+1:])
    for prefix, name in (('STEP', 'begin_ns'), ('STEP', 'end_ns'), ('START', 'prompt_ms'),
                         ('TOK', 'ns'), ('END', 'first_ns'), ('END', 'last_ns')):
        i = at('HY41SLOT '+prefix+' ')
        item = re.sub(name+r'=[0-9]+', name+'=1', lines[i])
        need(lines[i] != item, 'clock anchor')
        reject(lines[:i] + [item] + lines[i+1:])
    reject(lines, {**kwargs, 'allow_fixture': False})
    reject(lines, {**kwargs, 'width': 4})
    reject(lines, {**kwargs, 'expected': {FIRST: replace(single, ids=[51]*2049)}})
    reject(lines, {**kwargs, 'expected': {FIRST: replace(single, reason='stop')}})
    reject(lines, {**kwargs, 'expected': {FIRST: replace(single, reference={})}})
    as_bool = deepcopy(ref)
    as_bool['begin']['reset'] = True
    reject(lines, {**kwargs, 'expected': {FIRST: replace(single, reference=as_bool)}})
    as_float = deepcopy(ref)
    as_float['rows'][0]['at'] = float(as_float['rows'][0]['at'])
    reject(lines, {**kwargs, 'expected': {FIRST: replace(single, reference=as_float)}})
    bad_key = deepcopy(ref)
    bad_key['tiles'][('reader', False, 0)] = bad_key['tiles'].pop(('reader', 0, 0))
    reject(lines, {**kwargs, 'expected': {FIRST: replace(single, reference=bad_key)}})
    # A serial reference comparison must also reject a cache-only mismatch.
    i = at('HY41V2 TILE ')
    item = re.sub(r'data=[0-9a-f]{16}', 'data=0101010101010101', lines[i])
    need(lines[i] != item, 'tile hash anchor')
    reject(lines[:i] + [item] + lines[i+1:])
    return rejected


def main(exe, out):
    need(driver.BASE in out.resolve().parents and driver.BASE in exe.resolve().parents, 'unexpected CPU outputs')
    out.mkdir(mode=0o700)
    doc = dict(cpu_fixture=True, hardware=False, certified=False, rejected=short_wave(exe, out),
               admission_rejected={w: arena_checks(w) for w in (2, 4)})
    with patch.object(driver, 'audit', side_effect=replay):
        for width in (2, 4):
            one = driver.exercise(exe, out, width)
            (out / f'wave-{width}.json').write_text(json.dumps(one, sort_keys=True, indent=2)+'\n')
            doc[str(width)] = dict(requests=len(one['requests']), common=one['full_steps'],
                                   moves=sum(t['moves'] for t in one['requests'].values()),
                                   routing_rejected=one['fixture_routing_negatives'],
                                   steps=one['steps_by_width'],
                                   sha256=hashlib.sha256((out / f'wave-{width}.log').read_bytes()).hexdigest())
    (out / 'result.json').write_text(json.dumps(doc, sort_keys=True, indent=2)+'\n')
    print('PASS CPU lifecycle and fault checks', json.dumps(doc, sort_keys=True))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
