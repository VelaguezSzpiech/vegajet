#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise terminal routing using both retained tagged build proofs."""
from itertools import chain, repeat
import hashlib
import json
from pathlib import Path
import re
import sys

import ledger

FIRST = ledger.FIRST
need = ledger.need


def request(n, budget, last, reason='cancelled'):
    return ledger.Request(chain((98765,), repeat(119999, n-2), (last,)), budget, reason)


def inspect(path):
    def queued():
        return {FIRST: request(32768, 512, 84), FIRST+1: request(2049, 12, 120025)}

    def replay(seq):
        return ledger.read_ledger(seq, queued(), 4, allow_fixture=True)

    def rejected(seq):
        nonlocal blocked
        try:
            replay(seq)
        except ValueError:
            blocked += 1
        else:
            raise AssertionError('unsafe terminal accepted')

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    blocked = 0
    logs = path / 'pipe'
    summary = json.loads((path/'pipe.log').read_text().split('loop ', 1)[1])
    need(summary['cpu_fixture'] and not summary['hardware'] and not summary['certified']
         and summary['tagged'], 'unsafe classification')
    for wave in summary['waves']:
        need(wave.pop('log_sha256') == sha(logs/f'wave-{wave["width"]}.log'), 'trace changed')
    lines = (logs/'queued.log').read_text().splitlines(keepends=True)
    job = replay(lines)
    first, second = [job['requests'][str(key)] for key in (FIRST, FIRST+1)]
    need(first['progress'] > 0 and not second['progress'] and
         first['count'] == second['count'] == 0 and
         not second['load_ns'] and first['load_ns'] <= second['accepted_ns'] <= second['end_ns']
         <= first['end_ns'] and not job['common_runs'], 'queue/reader cancellation order')
    for prefix in ('HY41SLOT ACCEPT id='+str(FIRST+1),
                   'HY41SLOT END id='+str(FIRST+1),
                   'HY41V2 PREFILL_CANCEL ', 'HY41V2 END ',
                   'HY41SLOT END id='+str(FIRST)+' ', 'HY41SLOT DRAIN '):
        i = next(i for i, line in enumerate(lines) if line.startswith(prefix))
        rejected(lines[:i] + lines[i+1:])
        rejected(lines[:i+1] + lines[i:])
    for before, after in (('phase=reader ', 'phase=recompute '), ('slot=4 ', 'slot=2 '),
                          ('reason=cancelled ', 'reason=length '), ('count=0 ', 'count=1 '),
                          ('gen=0 ', 'gen=1 '), ('first_ns=0', 'first_ns=2')):
        rejected([x.replace(before, after) for x in lines])
    rejected([re.sub(' at=[0-9]+', ' at=0', x) for x in lines])
    rejected([x.replace(f'case=ask-{FIRST}', f'case=ask-{FIRST+1}') for x in lines])
    for name in ('early-eof.log', 'pressure.log', 'denied.log'):
        with (logs/name).open('rb') as f:
            rejected(f)
    with (logs/'fragment.log').open('rb') as f:
        control = ledger.read_ledger(f, {
            FIRST: request(258048, 12, 120025, 'stop'),
            FIRST+1: request(32768, 512, 33)}, 2, allow_fixture=True)
    one, two = [control['requests'][str(key)] for key in (FIRST, FIRST+1)]
    need(one['count'] == 1 and one['rounds'] == 0 and one['progress'] == 258048 and
         two['count'] == 0 and 0 < two['progress'] < two['prompt'] and
         not control['common_runs'] and not control['all_exact'], 'wrong fragmented terminal')
    return summary, dict(rejected=blocked, active_and_waiting=True, prefill_cancel=True,
                         early_eos=True, drain=True, evidence_sha256=sha(path/'evidence.sha256'))


def run(a, b):
    first, output_a = inspect(a)
    second, output_b = inspect(b)
    need(ledger.exact(first, second), 'optimized and sanitizer controls differ')
    return dict(cpu_fixture=True, hardware=False, certified=False, optimized=output_a,
                sanitizer=output_b, controls_exact=True, controls=first['controls'], waves=first['waves'])


if __name__ == '__main__':
    print(json.dumps(run(*map(Path, sys.argv[1:])), indent=2, sort_keys=True))
