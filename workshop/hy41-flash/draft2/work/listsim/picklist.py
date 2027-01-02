#!/usr/bin/env python3
"""picklist.py   choice + list (two launches) against the merged launch, built code, every byte of memory compared; k = 1..4, several random inputs, one row failed."""
import sys, struct, subprocess
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
B = '/srv/dev-bulk/builds/hy41/draft2'; O = [l.split() for l in subprocess.run([B+'/vr/rows_ka2', B+'/vr/box.bin'], capture_output=True, text=True, timeout=10).stdout.split('\n') if l]
print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12], flush=True)
C = {k: isa.Code(f'{B}/rmk/mod/{k}.hsaco') for k in ('vj_hy41_split_pick2_rows', 'vj_hy41_split_pick2_list', 'vj_hy41_rows_list')}
KA = {int(l[1]): bytes.fromhex(l[2]) for l in O if l[0] == 'pick'}; X = 0x190000000000; fail = 0; box = np.fromfile(B+'/vr/box.bin', np.uint8)
def go(k, ka, wg, n, mem): return card.launch(C[k], k, ka, (n*wg, 1, 1), (wg, 1, 1), mem, threads=1, dry=False)['us']
for k in (1, 2, 3, 4):
    ta = []; tl = []; tb = []; bad = 0
    for t in range(6):
        rng = np.random.default_rng(t); f = lambda n, s: (rng.standard_normal(n)*s).astype(np.float32).view(np.uint8).copy()
        io = f(0x20000, 1.0); io[0x60000:0x63000] = 0; ex = np.zeros(8192, np.uint8)
        M = [(0x140000000000, io), (0x170000000000, box.copy()), (0x180000000000, f(512, (.1, 3., 20.)[t % 3])), (X, ex)]
        ka = KA[k]; ids = struct.unpack_from('<Q', ka, 48)[0]; st = struct.unpack_from('<Q', ka, 32)[0]
        if t == 5: M[1][1][st-M[1][0]:][:4] = (1, 0, 0, 0)
        a = [(v, x.copy()) for v, x in M]; b = [(v, x.copy()) for v, x in M]
        ta.append(go('vj_hy41_split_pick2_rows', ka, 512, k, a)); tl.append(go('vj_hy41_rows_list', struct.pack('<QQQII', ids, X, X+4096, k, 512), 64, 1, a))
        tb.append(go('vj_hy41_split_pick2_list', ka + struct.pack('<QQQ', X, X+4100, X+4096), 512, k, b))
        d = {hex(v): int((x != y).sum()) for (v, x), (_, y) in zip(a, b) if (x != y).any()}; n = int(a[3][1][0]); bad += bool(d) or not n
        if d: print('  different', t, d, n)
    fail += bad; print(f'k={k}: choice {np.mean(ta):.2f} + list {np.mean(tl):.2f} us, merged {np.mean(tb):.2f} us, distinct in the last input {n}, {bad} of 6 wrong', flush=True)
print('FAIL' if fail else 'PASS')
