#!/usr/bin/env python3
"""k token rows in one launch against k launches: published simulator, card 0. ESTIMATE. The gap between launches is not in it (0.8 to 0.96 us MEASURED, or 0 to overlap)."""
import sys, subprocess
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
B = '/srv/dev-bulk/builds/hy41/plain2/rows'; O = subprocess.run([B+'/rows_ka', B+'/box.bin'], capture_output=True, text=True, timeout=10).stdout.split('\n')
print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12])
rng = np.random.default_rng(1); f32 = lambda n, s=1.0: (rng.standard_normal(n)*s).astype(np.float32).view(np.uint8).copy()
mem = lambda: [(0x100000000000, np.zeros(168*6144, np.uint8)), (0x110000000000, np.zeros(520*3264, np.uint8)), (0x120000000000, np.zeros(1024*3264, np.uint8)), (0x140000000000, f32(0x20000)), (0x150000000000, np.zeros(8 << 20, np.uint8)),
    (0x160000000000, np.zeros(8 << 20, np.uint8)), (0x170000000000, np.fromfile(B+'/box.bin', np.uint8)), (0x180000000000, f32(512, .1))]
K = {'first': ('vj_hy41_split_first2_rows', 192), 'pick': ('vj_hy41_split_pick2_rows', 512), 'first1': ('vj_hy41_split_first2', 192), 'pick1': ('vj_hy41_split_pick2', 512)}
for line in sorted(filter(None, O), key=lambda s: not s.split()[0].endswith('1')):
    n, g, h = line.split(); k, wg = K[n]; a = bytes.fromhex(h); g = int(g); s = mem()
    r = card.launch(isa.Code(f'{B}/mod/{k}.hsaco'), k, a, (g*wg, 1, 1), (wg, 1, 1), s, threads=4)
    bad = int(s[6][1][0:].view(np.uint32)[int.from_bytes(a[32:40], 'little')-0x170000000000 >> 2]) if n.startswith('pick') else '-'
    print(f"{k:28} {g:4d} groups {r['us']:6.2f} us from memory {r['dram_b']/1e6:5.2f} MB status {bad}", flush=True)
