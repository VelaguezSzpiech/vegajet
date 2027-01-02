#!/usr/bin/env python3
"""args.check.py TRACE.tsv: are the recorded launch arguments whole? The implicit block (block counts, group sizes) that the launcher wrote
behind the explicit arguments must agree with grid and block of the packet, and every pointer argument must be a card address or 0."""
import re, struct, sys
from collections import Counter
T = {m[1]: (int(m[2]), int(m[3], 16)) for m in re.finditer(r'\{"(\w+)", (\d+)u, 0x([0-9a-f]+)ull\}', open('../src/core/kernarg_pointers.inc').read())}
n, bad, seen, noexp = Counter(), Counter(), Counter(), Counter()
for l in open(sys.argv[1]):
    t = l.rstrip('\n').split('\t')
    if t[0] != 'P' or t[4] == 'BARRIER': continue
    k = t[4].split('@')[0]; k = re.sub(r'\.v0$', '', k); seen[k] += 1
    if len(t) != 18: bad[k, 'columns'] += 1; continue
    if t[17] == '-': bad[k, 'unknown arguments'] += 1; continue
    gx, gy, wx = map(int, t[5:8]); gz, wy, wz, lds, size = map(int, t[12:17]); a = bytes.fromhex(t[17])
    if len(a) != size: bad[k, 'length'] += 1; continue
    if k not in T: noexp[k] += 1; continue
    exp, ptr = T[k]; h = (exp+7) & ~7
    if k == 'kfd_memcpy_u32': ptr = 0x3  # (dst, src, n_u32): the table marks the count as a pointer too, see upload_device_sdma.cpp
    if size >= h+24:
        if struct.unpack_from('<3I6H', a, h) != (gx//wx, gy//wy, gz//wz, wx, wy, wz, gx % wx, gy % wy, gz % wz): bad[k, 'implicit block'] += 1
        else: n['implicit block agrees'] += 1
    else: n['kernel declares no implicit block'] += 1
    p = [struct.unpack_from('<Q', a, 8*i)[0] for i in range(exp//8) if ptr >> i & 1]
    if not any(p): bad[k, 'all pointers 0'] += 1
    if any(x and not 1 << 20 < x < 1 << 48 for x in p): bad[k, 'pointer out of range'] += 1
print(sum(seen.values()), 'launches,', len(seen), 'kernels;', dict(n), '; not in the pointer table:', dict(noexp)); print('PASS' if not bad else f'FAIL {dict(bad)}')
sys.exit(bool(bad))
