#!/usr/bin/env python3
"""Accuracy report for run_accuracy.sh dumps (coordinator 05:38):
for each seed (o=original repeated, v=varied jitter) and position (200000,1000000),
compare whole logit rows of fused+stripecore vs plain q8s+stripecore (a) and
plain nudge vs plain (b), 5 steps each; limit a <= 3*b, same first token.
"""
import struct, sys, os
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else '/srv/dev-bulk/builds/hy41/core/dump-acc'
def read(path):
    logits, best = {}, {}
    with open(path, 'rb') as f:
        assert f.read(4) == b'HYG1', path
        while True:
            tag = f.read(4)
            if tag != b'REC1': break
            nlen = struct.unpack('<I', f.read(4))[0]
            name = f.read(nlen).decode()
            layer, pos, kind, nd = struct.unpack('<iiII', f.read(16))
            dims = struct.unpack(f'<{nd}Q', f.read(8 * nd))
            n = int(np.prod(dims))
            v = np.frombuffer(f.read(4 * n), '<f4' if kind == 0 else '<i4')
            if name == 'logits': logits[pos] = v.astype(np.float64)
            elif name == 'argmax': best[pos] = int(v[0])
    return logits, best
def rel(a, b):
    # logits are full-vocab rows; use plain as reference b
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300)), float(np.abs(a - b).max())
bad = False
for seed, sname in (('o', 'original'), ('v', 'varied')):
    for base, pname in ((200000, '200000'), (1000000, '1000000')):
        stem = f'{seed}{"200" if base == 200000 else "1m"}'
        P, Pb = read(f'{D}/plain/{stem}.hyg')
        N, Nb = read(f'{D}/plain/{stem}n.hyg')
        F, Fb = read(f'{D}/fused/{stem}.hyg')
        poss = sorted(P)
        print(f'== seed {sname} ({seed}) position {pname}: positions {poss}')
        first_ok = Fb.get(base) == Pb.get(base)
        print(f'   first token at {base}: plain {Pb.get(base)} fused {Fb.get(base)} nudge {Nb.get(base)} same={first_ok}')
        if not first_ok: bad = True
        worst = 0.0
        for pos in poss:
            a, da = rel(F[pos], P[pos])
            b, db = rel(N[pos], P[pos])
            ratio = (a / b) if b > 0 else (0.0 if a == 0 else float('inf'))
            worst = max(worst, ratio)
            ok = (a <= 3.0 * b) if b > 0 else (a == 0.0)
            if not ok: bad = True
            print(f'   pos {pos}: a fused-plain relL2 {a:.3e} maxdiff {da:.4f}; b nudge-plain relL2 {b:.3e} maxdiff {db:.4f}; a/b {ratio:.3f} {"PASS" if ok else "FAIL"}')
        print(f'   worst a/b {worst:.3f} -> {"PASS" if worst <= 3.0 else "FAIL"}')
print('ACCURACY REPORT', 'FAIL' if bad else 'PASS')
sys.exit(1 if bad else 0)
