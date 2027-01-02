#!/usr/bin/env python3
"""dumpdiff.py A.hyg B.hyg [FROM TO]   compare two golden dumps record by record; records cut off at the end are ignored."""
import sys, struct, os, numpy as np, collections
def rd(p):
    b = open(p, 'rb').read(); o = 4; r = {}
    while o + 8 <= len(b) and b[o:o+4] == b'REC1':
        n, = struct.unpack_from('<I', b, o+4); q = o+8+n
        if q+16 > len(b): break
        nm = b[o+8:q].decode(); l, pos, t, nd = struct.unpack_from('<iiII', b, q); q += 16
        d = struct.unpack_from(f'<{nd}Q', b, q); q += 8*nd; c = int(np.prod(d)); s = c*(2 if t == 2 else 4)
        if q+s > len(b): break
        r[nm, l, pos] = np.frombuffer(b, {0:'<f4',1:'<i4',2:'<f2'}[t], c, q); o = q+s
    return r
a, b = rd(sys.argv[1]), rd(sys.argv[2]); lo, hi = (int(x) for x in (sys.argv[3:5] or (0, 10**9)))
s = collections.defaultdict(lambda: [0, 0, 0., 0])
for k in a.keys() & b.keys():
    if not lo <= k[2] < hi: continue
    x, y = a[k], b[k]; e = s[k[0]]; e[0] += 1
    if x.tobytes() != y.tobytes():
        e[1] += 1
        if x.dtype.kind == 'f': e[2] = max(e[2], float(np.linalg.norm(x.astype('f8')-y)/np.linalg.norm(x.astype('f8'))))
        else: e[3] += set(x.tolist()) != set(y.tolist())
for n, e in sorted(s.items()): print(f'{n:16s} common {e[0]:6d} differ {e[1]:6d}  worst relL2 {e[2]:.2e}  other set {e[3]}')
