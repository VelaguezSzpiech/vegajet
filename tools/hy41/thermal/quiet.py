#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Avoid starting a single sensor acquisition just as a publication burst begins."""
import hashlib
from launch import paired,single

BASE='ab376b29fca20cce8a942d1e4f31c9333776b542d29122d92f1f68efbe30c9d6'

def guard():
    src=paired()
    if hashlib.sha256(src).hexdigest()!=BASE:
        raise ValueError('unknown paired supervisor')
    # The helper is deliberately inserted *before* opening either file.
    # Preserve the reviewed one-shot reader, interlocks and all deadlines.
    text=single(src.decode(),'def stable_watcher_inputs(root, started, interlocks):',r'''def writer_imminent(pair, elapsed):
    # Only a scheduling hint. Wall time cannot validate a source or extend
    # either the monotonic admission or the publication budget. Per-device
    # updates normally cluster in a short burst before scalar replacement.
    # Once the budget for the hint is spent, require the original two clean
    # metadata snapshots and perform the same one-shot checked acquisition.
    if elapsed >= 54_000_000:
        return False
    scalar, devices = pair[0][3], pair[1][3]
    now = time.time_ns()
    if devices > scalar and 0 <= now-devices < 14_000_000:
        return True
    if elapsed >= 30_000_000:
        return False
    # Observed first temp-file creation clusters at 866 and 960 ms after
    # the last scalar rename on this host. A different cadence merely loses
    # the hint. Never wait here on an observed value, fault or failed read.
    age = now - scalar
    return (852_000_000 <= age < 880_000_000 or
            946_000_000 <= age < 974_000_000)


def stable_watcher_inputs(root, started, interlocks):''')
    return single(text,'''        if not (0 <= time.monotonic_ns() - started <= 80_000_000):
            raise RuntimeError('watcher publication did not settle')
        if after is not None and before == after:
            break''','''        elapsed = time.monotonic_ns() - started
        if not (0 <= elapsed <= 80_000_000):
            raise RuntimeError('watcher publication did not settle')
        if after is not None and before == after and not writer_imminent(after, elapsed):
            if not (elapsed <= time.monotonic_ns() - started <= 80_000_000):
                raise RuntimeError('late watcher acquisition start')
            break''').encode()

if __name__=='__main__':
    print(hashlib.sha256(guard()).hexdigest())
