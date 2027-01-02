#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Mandatory per-frame TP3 inventory and RAS gate for the striped canary.

The pinned split_guard supervisor still owns gpuq verification, the thermal frame,
process group, stop signals and wait. A stricter Watch subclass checks all
three cards before EVERY publication. A fault propagates into split_guard's finally
block, so it kills and reaps its child. A blocked sampler cannot refresh heat.
There is no general command, sysfs path, inventory or policy option.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import sys
import time

SUP = Path('/srv/dev-bulk/builds/hy41/cert-1229-1229/live6n-readonly/build/engines/hy41')
PINS = {
    'guarded.py': 'ab376b29fca20cce8a942d1e4f31c9333776b542d29122d92f1f68efbe30c9d6',
    'watch.so': '20be5679da6417312bf01155bb3d8ee5bcc264910b054ec06d71ce11b4e4d0de',
    'watch.uid': '42d441a0caed1ab12757ddf695973f4986ff16c7ffa04b3213f5d6119e403618',
}
BDFS = ('pci-card-1', 'pci-card-2', 'pci-card-3')
UIDS = ('a000000000000001', 'a000000000000002', 'a000000000000003')
BLOCKS = ('umc', 'gfx', 'sdma', 'mmhub')
MAX_GAP_NS = 750_000_000
MAX_SCAN_NS = 200_000_000


def need(ok, text):
    if not ok:
        raise ValueError(text)


def load_split_guard():
    for name, digest in PINS.items():
        path = SUP/name
        need(not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
             'unsealed split_guard supervisor ' + name)
    spec = importlib.util.spec_from_file_location('hy41_stripes_split_guard', SUP/'guarded.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def root_text(path):
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb', buffering=0) as src:
        st = os.fstat(fd)
        # Standard sysfs files may allow group root writes. A non-root owner
        # or write access for others cannot attest a policy value.
        need(stat.S_ISREG(st.st_mode) and st.st_uid == 0 and not st.st_mode & 0o002
             and (st.st_gid == 0 or not st.st_mode & 0o020), 'untrusted sysfs attribute')
        text = src.read(4097)
        need(text and len(text) <= 4096 and b'\x00' not in text, 'invalid sysfs size')
        return text.decode('ascii').strip()


def ras(text, block):
    result = {}
    for line in text.splitlines():
        m = re.fullmatch(r'(ue|ce|de):[ \t]*([0-9]+)', line.strip())
        need(m and m[1] not in result, 'malformed RAS ' + block)
        result[m[1]] = int(m[2])
    need(set(result) == ({'ue', 'ce', 'de'} if block == 'umc' else {'ue', 'ce'}),
         'incomplete RAS ' + block)
    return result


def read_hardware():
    root = Path('/sys/bus/pci/drivers/amdgpu')
    cards = []
    for path in sorted(root.iterdir()):
        if not re.fullmatch(r'[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]', path.name):
            continue
        device = root_text(path/'device')
        if device not in ('0x66a0', '0x66a1'):
            continue
        need(path.name in BDFS and path.resolve(strict=True).name == path.name and
             root_text(path/'vendor') == '0x1002', 'unexpected AMD device')
        uid = root_text(path/'unique_id')
        hw, = (path/'hwmon').iterdir()
        cap = root_text(hw/'power1_cap')
        need(re.fullmatch(r'[0-9]+', cap), 'malformed power cap')
        errors = {b: ras(root_text(path/'ras'/(b+'_err_count')), b) for b in BLOCKS}
        need(root_text(path/'unique_id') == uid, 'device changed while reading RAS')
        cards.append(dict(bdf=path.name, uid=uid, device=device, cap_uw=int(cap), errors=errors))
    return cards


def validate(record, prev):
    need(type(record) is dict and set(record) == {'seq', 'start_ns', 'end_ns', 'cards'}, 'bad RAS record')
    n, t, u = (record[k] for k in ('seq', 'start_ns', 'end_ns'))
    need(all(type(v) is int for v in (n, t, u)) and n == (prev['seq'] + 1 if prev else 0)
         and 0 < t <= u <= t + MAX_SCAN_NS, 'slow or malformed RAS sample')
    if prev:
        need(prev['end_ns'] < t and u - prev['start_ns'] <= MAX_GAP_NS,
             'stale or reordered RAS sample')
    cards = record['cards']
    need(type(cards) is list and len(cards) == len(BDFS), 'missing or unexpected TP3 device')
    for i, card in enumerate(cards):
        need(type(card) is dict and set(card) == {'bdf', 'uid', 'device', 'cap_uw', 'errors'} and
             (card['bdf'], card['uid']) == (BDFS[i], UIDS[i]) and
             card['device'] in ('0x66a0', '0x66a1'), 'rank identity mismatch')
        need(type(card['cap_uw']) is int and 0 < card['cap_uw'] <= 200_000_000, 'unsafe power cap')
        errors = card['errors']
        need(type(errors) is dict and set(errors) == set(BLOCKS), 'missing RAS block')
        for block, values in errors.items():
            need(type(values) is dict and set(values) ==
                 ({'ue', 'ce', 'de'} if block == 'umc' else {'ue', 'ce'}), 'missing RAS counter')
            need(all(type(v) is int and 0 <= v < 1 << 64 and (k == 'ce' or v == 0)
                     for k, v in values.items()), 'UE, DE or invalid RAS count')
        if prev:
            need(card == prev['cards'][i], 'device, cap or RAS counters changed')


def unique(pairs):
    out = dict(pairs)
    need(len(pairs) == len(out), 'duplicate receipt field')
    return out


def read_log(path, start, end):
    prev = None
    with path.open('rb') as f:
        for i, line in enumerate(f):
            need(len(line) < 4096 and line.endswith(b'\n'), 'truncated RAS evidence')
            rec = json.loads(line, object_pairs_hook=unique)
            validate(rec, prev)
            if not prev:
                need(start <= rec['start_ns'] <= start + MAX_GAP_NS, 'missing initial RAS coverage')
            prev = rec
    need(prev and prev['seq'] >= 2 and prev['end_ns'] <= end <= prev['start_ns'] + MAX_GAP_NS,
         'missing terminal RAS coverage')
    return dict(samples=prev['seq']+1, inventory=list(UIDS), last_ns=prev['end_ns'])


class Monitor:
    def __init__(self, stream):
        self.stream, self.prev, self.start = stream, None, None

    def observe(self):
        t = time.monotonic_ns()
        if self.start is None:
            self.start = t
            print('STRIPED_RAS_START', t, flush=True)
        record = {'seq': self.prev['seq']+1 if self.prev else 0, 'start_ns': t,
                  'cards': read_hardware(), 'end_ns': time.monotonic_ns()}
        validate(record, self.prev)
        print(json.dumps(record, sort_keys=True, separators=(',', ':')), file=self.stream, flush=True)
        need(0 <= time.monotonic_ns() - t <= MAX_SCAN_NS, 'late RAS publication')
        self.prev = record


def supervise(split_guard, command, monitor):
    # A fresh imported module is confined to this supervisor process. Preserve
    # every operation in split_guard, including its initial Watch constructor and
    # return value for cooldown. All fallible RAS work precedes publication.
    base = split_guard.Watch

    class CheckedWatch(base):
        def publish(self, path):
            monitor.observe()
            ready = super().publish(path)
            need(0 <= time.monotonic_ns() - monitor.prev['start_ns'] <= MAX_GAP_NS,
                 'RAS lost during thermal publication')
            return ready

    split_guard.Watch = CheckedWatch
    try:
        rc = split_guard.supervise(command)
        monitor.observe()
        return rc
    finally:
        split_guard.Watch = base


def run(slug):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if re.fullmatch('slots2[a-z0-9]{1,14}',slug):
        import canary_slots as test
    elif re.fullmatch('slots4[a-z0-9]{1,14}',slug):
        import canary_stripes as test
    else:
        raise ValueError('unrecognized supervised batch')
    out, native = test.recheck_child(slug)
    split_guard = load_split_guard()
    with (out/'ras.jsonl').open('x') as stream:
        monitor = Monitor(stream)
        # split_guard may wait for a cool start after queue verification. Bound
        # only the actual sample interval, including the final child wait.
        try:
            rc = supervise(split_guard, native, monitor)
        except Exception as exc:
            print('HY41 guard refusal', str(exc), file=sys.stderr, flush=True)
            return 75
        need(monitor.prev and monitor.prev['seq'] >= 2, 'missing supervised RAS sequence')
        end = time.monotonic_ns()
        print('STRIPED_RAS_END', end, monitor.prev['seq']+1, flush=True)
        return rc


if __name__ == '__main__':
    os.umask(0o077)
    try:
        need(len(sys.argv) == 2, 'need sealed striped run name')
        sys.exit(run(sys.argv[1]))
    except Exception as error:
        print('HY41 guard refusal', error, file=sys.stderr)
        sys.exit(75)
