#!/usr/bin/env python3
"""k one-row launches of router and choice against one merged launch: random weights, every byte of memory compared. Newest simulator."""
import sys, os, subprocess
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
B = '/srv/dev-bulk/builds/hy41/draft2'; O = [l.split() for l in subprocess.run([B+'/vr/rows_ka2', B+'/vr/box.bin'], capture_output=True, text=True, timeout=10).stdout.split('\n') if l]
print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12], flush=True)
rng = np.random.default_rng(1)
f32 = lambda n, s=1.0: (rng.standard_normal(n)*s).astype(np.float32).view(np.uint8).copy()
bf16 = lambda n: ((rng.standard_normal(n)*.05).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).view(np.uint8).copy()
q8 = lambda n: rng.integers(0, 0x30, n, dtype=np.uint8)          # finite and small as a scale, any small number as a weight; the signs come from x
M = [(0x100000000000, bf16(168*3072)), (0x110000000000, q8(520*3264)), (0x120000000000, q8(1024*3264)), (0x140000000000, f32(0x20000)), (0x150000000000, np.zeros(8 << 20, np.uint8)),
     (0x160000000000, np.zeros(8 << 20, np.uint8)), (0x170000000000, np.fromfile(B+'/vr/box.bin', np.uint8)), (0x180000000000, f32(512, .1))]
M[3][1][0x60000:0x63000] = 0
K = {'first': ('vj_hy41_split_first2_rows', 192), 'pick': ('vj_hy41_split_pick2_rows', 512), 'first1': ('vj_hy41_split_first2', 192), 'pick1': ('vj_hy41_split_pick2', 512)}
MOD = {}
for n, (k, _) in K.items(): MOD[k] = next(p for p in (f'{B}/eng6/mod/{k}.hsaco', f'/srv/dev-bulk/builds/hy41/plain2/rows/mod/{k}.hsaco') if os.path.exists(p))
def run(mem, line):
    n, g, h = line; k, wg = K[n.split('.')[0]]; return card.launch(isa.Code(MOD[k]), k, bytes.fromhex(h), (int(g)*wg, 1, 1), (wg, 1, 1), mem, threads=4, dry=False)['us']
bad = 0
for kind in ('first', 'pick'):
    one = {l[0]: l for l in O if l[0].startswith(kind+'1.')}; many = [l for l in O if l[0] == kind]
    for k in (1, 2, 3, 4):
        a = [(v, x.copy()) for v, x in M]; b = [(v, x.copy()) for v, x in M]
        t1 = [run(a, one[f'{kind}1.{m}']) for m in range(k)]; t = run(b, many[k-1])
        d = {hex(v): int((x != y).sum()) for (v, x), (_, y) in zip(a, b) if (x != y).any()}; w = sum(int((x != y).sum()) for (_, x), (_, y) in zip(a, M))
        ok = not d and w > 0; bad += not ok
        print(f'{kind:5} k={k}: {w} bytes written, different: {d or 0} | {"BITS EQUAL" if ok else "DIFFERENT"} | {k} single {sum(t1):.2f} us, merged {t:.2f} us', flush=True)
print('PASS' if not bad else 'FAIL')
