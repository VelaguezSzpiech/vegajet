#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Move the second metadata scan and the single paired read to C++20."""
import hashlib
from launch import paired,single

BASE='ab376b29fca20cce8a942d1e4f31c9333776b542d29122d92f1f68efbe30c9d6'
PAIR='048ad282a027ed33432868767676f6ae120d945bebd22c6125883527c5962b6d'

def guard():
    src=paired()
    if hashlib.sha256(src).hexdigest()!=BASE:
        raise ValueError('unknown paired supervisor')
    s=src.decode()
    begin=s.index('def read_root(')
    end=s.index('    # vrmem1_watch.py',begin)
    s=s[:begin]+r'''def pair_reader():
    import hashlib
    path = HERE / 'pair.so'
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != '048ad282a027ed33432868767676f6ae120d945bebd22c6125883527c5962b6d':
        raise ValueError('wrong sensor transport')
    acquire = ctypes.CDLL(str(path)).hy41_pair
    acquire.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64,
                        ctypes.POINTER(ctypes.c_char), ctypes.POINTER(ctypes.c_char)]
    acquire.restype = ctypes.c_int
    return acquire


def stable_watcher_inputs(root, started, interlocks, acquire):
'''+s[end:]
    begin=s.index('    before = available()')
    end=s.index('\n\nclass Watch:',begin)
    s=s[:begin]+r'''    one = ctypes.create_string_buffer(1025)
    both = ctypes.create_string_buffer(1025)
    directory = os.fsencode(root)
    while True:
        before = available()
        time.sleep(.002)
        interlocks()
        elapsed = time.monotonic_ns() - started
        if not (0 <= elapsed <= 80_000_000):
            raise RuntimeError('watcher publication did not settle')
        if before is None:
            continue
        # The writer often publishes one .devices record per card before
        # the scalar. Avoid the brief gaps between those renames. This is
        # a scheduling hint only. The monotonic deadline never moves.
        scalar, devices = before[0][3], before[1][3]
        if (elapsed < 54_000_000 and devices > scalar and
                0 <= time.time_ns() - devices < 14_000_000):
            continue
        identity = (ctypes.c_uint64*8)(*before[0], *before[1])
        code = acquire(directory, identity, started, one, both)
        if code == 10:
            # Only a pre-open second scan can return pending. No bytes
            # from either sensor have been opened, read or evaluated.
            interlocks()
            continue
        if code != 0:
            raise RuntimeError(f'watcher pair acquisition failed at stage {code}')
        if not (elapsed <= time.monotonic_ns() - started <= 80_000_000):
            raise RuntimeError('late watcher pair acquisition')
        interlocks()
        return one.value, both.value
'''+s[end:]
    s=single(s,"        self.sample = ctypes.CDLL", "        self.acquire = pair_reader()\n        self.sample = ctypes.CDLL")
    return single(s,'stable_watcher_inputs(self.root, t, self.interlocks)',
                  'stable_watcher_inputs(self.root, t, self.interlocks, self.acquire)').encode()

if __name__=='__main__':
    print(hashlib.sha256(guard()).hexdigest())
