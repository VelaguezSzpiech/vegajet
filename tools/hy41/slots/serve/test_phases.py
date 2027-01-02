#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Streaming phase controls from the real tagged CPU transport logs."""
from pathlib import Path
import hashlib
import json
import re
import ledger

ROOT = Path('/srv/dev-bulk/builds/hy41/cert-1229-1229/slots/serve/http-test-6')
need = ledger.need
FIRST = ledger.FIRST


def load(name, pin):
    raw = (ROOT/name).read_bytes()
    need(hashlib.sha256(raw).hexdigest() == pin, 'changed phase source')
    return raw.decode()


def stamp(line):
    return int(re.search(r'(?: |end_)ns=(\d+)', line)[1])


def wave(result):
    width = result['width']
    log = load(f'width-{width}.log', result['log_sha256']).splitlines(True)
    ix = next(i for i,t in enumerate(log) if t.startswith(f'HY41SLOT ACCEPT id={FIRST+width} '))
    lines = log[:ix]+log[-1:]
    expected = {int(q['id']): ledger.Request([77+i]*q['prompt'], q['tokens'])
                for i,q in enumerate(result['requests'][:width])}

    def check(data, jobs=expected):
        return ledger.read_ledger(data, jobs, width, allow_fixture=True)
    ref = check(lines)
    need(ref['cpu_fixture'] and not ref['certified'] and ref['full_steps'] == 25-width,
         'wrong first wave')
    positive = rejected = 0

    def trial(data, reason=None, jobs=expected):
        nonlocal positive, rejected
        try:
            answer = check(data, jobs)
        except ValueError as exc:
            if not reason or reason not in str(exc):
                raise
            rejected += 1
        else:
            need(not reason and answer['full_steps'] == ref['full_steps'],
                 f'impossible control passed or changed joint passes {reason}')
            positive += 1

    def move_accept(key, after, reason=None):
        data = lines.copy()
        p = next(i for i,t in enumerate(data) if t.startswith(f'HY41SLOT ACCEPT id={key} '))
        q = data.pop(p)
        dest = data.index(lines[after])+1
        data.insert(dest, re.sub(r'ns=\d+', f'ns={stamp(lines[after])+1}', q))
        trial(data, reason)

    first = next(i for i,t in enumerate(lines) if t.startswith('HY41SLOT LOAD '))
    need(lines[first+1].startswith('HY41V2 BEGIN '), 'initial transaction changed')
    move_accept(FIRST+1, first, 'interleaved initial load')
    # The first warm clear can pump before BEGIN. The first cold load cannot.
    if width == 4:
        warm = next(i for i,t in enumerate(lines) if t.startswith(f'HY41SLOT LOAD id={FIRST+1} '))
        move_accept(FIRST+3, warm)
        step = next(i for i,t in enumerate(lines) if t.startswith('HY41SLOT STEP epoch=4 '))
        one = next(i for i,t in enumerate(lines) if ' epoch=4 row=0 ' in t)
        two = next(i for i,t in enumerate(lines) if ' epoch=4 row=1 ' in t)
        need(one == 749 and stamp(lines[one]) == 11560701375650, 'audit witness moved')
        move_accept(FIRST+3, step)
        move_accept(FIRST+3, one, 'asynchronous event inside a committed pass')
        move_accept(FIRST+3, two)
        # LOAD cannot enter the legal command pump, which only receives
        # commands. The first address lease must fully retire first.
        data = lines.copy()
        pos = next(i for i,t in enumerate(lines) if t.startswith(f'HY41SLOT LOAD id={FIRST+2} '))
        item = data.pop(pos)
        data.insert(step+1, re.sub(r'ns=\d+',f'ns={stamp(lines[step])+1}',item))
        trial(data, 'overlapping or stale epoch')

    full = next(i for i,t in enumerate(lines)
                if t.startswith('HY41SLOT STEP ') and f' count={width} ' in t)
    # Pump may receive either a new request or a cancellation of one
    # already queued. Both are impossible inside a partially emitted batch.
    key = FIRST+width
    queued = {**expected, key: ledger.Request([23]*2049, 12, 'cancelled')}
    def insert(accept_at, cancel_at, error=None):
        now = stamp(lines[full])
        advance = max([now]+[stamp(t) for t in lines[full+1:cancel_at] if t.startswith('HY41SLOT ')])
        accepted = f'HY41SLOT ACCEPT id={key} gen=0 slot=4 count=0 ns={advance if accept_at==cancel_at else now}\n'
        end = f'HY41SLOT END id={key} gen=0 slot=4 count=0 ns={advance} reason=cancelled rounds=0 first_ns=0 last_ns=0\n'
        trial(lines[:accept_at]+[accepted]+lines[accept_at:cancel_at]+[end]+lines[cancel_at:], error, queued)

    insert(full+1, full+1)
    target = next(i for i,t in enumerate(lines[full+1:],full+1)
                  if t.startswith('HY41SLOT STEP '))
    commits = [i for i in range(full+1,target) if lines[i].startswith('HY41SLOT TOK ')]
    need(len(commits) == width, 'wrong common batch shape')
    insert(target, target)
    for i in commits[:-1]:
        insert(full+1, i+1, 'asynchronous event inside a committed pass')
        insert(i+1, i+1, 'asynchronous event inside a committed pass')
    # An ACCEPT may never split a diagnostic group, row/TOK pair, or
    # terminal rank/lifecycle pair. Reuse real timestamps without rewrites.
    row = next(i for i in range(full+1,target) if lines[i].startswith('HY41V2 ROW '))
    insert(row+1, row+1, 'incomplete diagnostics')
    insert(commits[0], commits[0], 'missing committed response')
    done = next(i for i in range(target,len(lines)) if lines[i].startswith('HY41V2 END '))
    insert(done, done, 'missing terminal trace')
    insert(done+1, done+1, 'missing terminal lifecycle')
    return dict(width=width, legal=positive, rejected=rejected, common=ref['full_steps'])


if __name__ == '__main__':
    data = json.loads(load('result.json','1da077a74d8e1d080f28027a576270c6591b2884e667a299d7989d8964a33f4c'))
    print(json.dumps([wave(r) for r in data['results']],sort_keys=True))
