#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU fault injection only. No queue calls, sysfs reads, KFD or model process."""
from contextlib import ExitStack
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stripe_watch as watch


def cards():
    result = []
    for i, uid in enumerate(watch.UIDS):
        errors = {b: {'ue': 0, 'ce': 0} for b in watch.BLOCKS}
        errors['umc']['de'] = 0
        result.append(dict(bdf=watch.BDFS[i], uid=uid, device='0x66a1',
                           cap_uw=200000000, errors=errors))
    return result


def rejected(fn):
    try:
        fn()
    except (ValueError, KeyError, OSError):
        return 1
    raise AssertionError('unsafe sample accepted')


def tests():
    n = 0
    base = dict(seq=1, start_ns=26, end_ns=27, cards=cards())
    prev = dict(seq=0, start_ns=16, end_ns=17, cards=cards())
    watch.validate(base, prev)
    for k, v in [('seq', True), ('seq', 0), ('seq', 99), ('start_ns', 17), ('start_ns', -30),
                 ('end_ns', 25), ('end_ns', 200000027), ('end_ns', 26.0)]:
        n += rejected(lambda: watch.validate({**base, k: v}, prev))
    n += rejected(lambda: watch.validate(dict(base, start_ns=750000016, end_ns=750000017), prev))
    for k in ('umc', 'gfx'):
        required = 'ue: 0\nce: 2' + ('\nde: 0' if k == 'umc' else '')
        assert watch.ras(required, k)['ce'] == 2
        for text in ['', 'ue: 0', 'ue: -1\nce: 0', required+'\nue: 0', required+'\nwat: 5',
                     required+'x', 'ue: 0 ce: 0 de: 0', 'ue: 0\nde: 0\nce: nan']:
            n += rejected(lambda: watch.ras(text, k))
    for i in range(3):
        q = deepcopy(base)
        q['cards'].pop(i)
        n += rejected(lambda: watch.validate(q, prev))
        for k, v in [('bdf', watch.BDFS[(i+1)%3]), ('uid', watch.UIDS[(i+1)%3]),
                     ('device', '0x99'), ('cap_uw', 0), ('cap_uw', 200000001),
                     ('cap_uw', 100000000), ('cap_uw', True), ('errors', {})]:
            q = deepcopy(base)
            q['cards'][i][k] = v
            n += rejected(lambda: watch.validate(q, prev))
        for b in watch.BLOCKS:
            q = deepcopy(base)
            del q['cards'][i]['errors'][b]
            n += rejected(lambda: watch.validate(q, prev))
            for k in base['cards'][i]['errors'][b]:
                for v in [1, -1, 0.0, False, None, 2**64]:
                    q = deepcopy(base)
                    if v is None:
                        del q['cards'][i]['errors'][b][k]
                    else:
                        q['cards'][i]['errors'][b][k] = v
                    n += rejected(lambda: watch.validate(q, prev))
    print('PASS CPU RAS inventory, counter and time mutations', n)


def exercise(root, fault):
    split_guard = watch.load_split_guard()
    request = []
    path = root/f'{fault}.pid'
    log = root/f'{fault}.jsonl'
    heat = []
    signums = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    old = {sig: signal.getsignal(sig) for sig in signums}

    # Keep split_guard's actual supervise, thermal publish and final killpg/wait.
    # Substitute only external boundaries in this TEST process. No hardware
    # or queue operation is executed. The only child is a CPU sleep process.
    def no_external(command, **kw):
        assert command == ['gpuq', 'verify'] and kw == dict(check=True, timeout=5)
        request.append(command)

    def fake_init(self):
        self.last_sample_ns, self.sequence, self.report_samples = None, 0, False
        self.uid = b'unit-test'
        self.root = self.project = root
        self.limits, self.peaks, self.paused = (72, 81, 126), [0]*3, False
        self.poll = type('NoEvents', (), {'poll': lambda *_: []})()

        def sample(uid, scalar, devices, values):
            assert uid == b'unit-test' and scalar == devices == b'fixture'
            heat.append(True)
            for i, value in enumerate([50, 55, 85]):
                values[i] = value
            return 0
        self.sample = sample

    tick = 0

    def readings():
        nonlocal tick
        tick += 1
        a = cards()
        if fault == 'startup':
            a.pop()
        if tick == 3:
            if fault == 'wrong_rank':
                a[1]['uid'] = a[2]['uid']
            if fault == 'missing':
                a.pop()
            if fault == 'unreadable':
                raise OSError('fixture read failure')
            if fault in ('ue', 'de', 'ce'):
                a[2]['errors']['umc'][fault] += 1
            if fault == 'stale':
                time.sleep(.21)
        return a

    code = ('import os,pathlib,time; '
            'assert pathlib.Path(os.environ["HY41_HEAT"]).read_text().startswith("50 55 85 0 "); '
            f'pathlib.Path({str(path)!r}).write_text(str(os.getpid())); '
            f'time.sleep({.44 if fault=="ok" else 4})')
    before = time.monotonic()
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, GPUQ_CARDS='0,1,2', GPUQ_JOB_ID='UNIT-TEST-ONLY'))
            stack.enter_context(patch.object(split_guard.subprocess, 'run', side_effect=no_external))
            stack.enter_context(patch.object(split_guard.Watch, '__init__', fake_init))
            stack.enter_context(patch.object(split_guard, 'stable_watcher_inputs',
                                             return_value=(b'fixture',b'fixture')))
            stack.enter_context(patch.object(watch, 'read_hardware', side_effect=readings))
            with log.open('x') as out:
                m = watch.Monitor(out)
                call = lambda: watch.supervise(split_guard, [sys.executable, '-I', '-B', '-c', code], m)
                if fault == 'ok':
                    assert call() == 0
                else:
                    rejected(call)
            assert request == [['gpuq', 'verify']]
    finally:
        for sig, value in old.items():
            signal.signal(sig, value)
    if fault == 'startup':
        assert not heat and not path.exists()
    else:
        pid = int(path.read_text())
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass
        else:
            raise AssertionError('child was not reaped by the split_guard supervisor')
        assert not Path(f'/proc/{pid}').exists()
    if fault == 'ok':
        end = time.monotonic_ns()
        result = watch.read_log(log, m.start, end)
        assert result['samples'] == len(heat)+1
        rejected(lambda: watch.read_log(log, m.start+1, end))
        rejected(lambda: watch.read_log(log, m.start, end+watch.MAX_GAP_NS))
        lines = log.read_bytes().splitlines(keepends=True)
        for i, data in enumerate([lines[:-1]+lines[:1], lines[:1], list(reversed(lines)),
                                  lines[:-1]+[lines[-1].strip()], lines[1:]]):
            bad = root/f'corrupt-{i}.log'
            bad.write_bytes(b''.join(data))
            rejected(lambda: watch.read_log(bad, m.start, end))
    elif fault != 'startup':
        assert len(heat) == 2 and time.monotonic() - before < 3
    print('PASS CPU split_guard loop', fault, 'frames', len(heat), 'child',
          'never launched' if fault == 'startup' else 'reaped')


if __name__ == '__main__':
    os.umask(0o077)
    tests()
    with tempfile.TemporaryDirectory(prefix='watch-test-') as name:
        for f in ('startup', 'ok', 'missing', 'wrong_rank', 'ue', 'de', 'ce', 'stale', 'unreadable'):
            exercise(Path(name), f)
    print('CPU fixtures only. Mocked queue, RAS and thermal sensor boundaries. No admission or inference.')
