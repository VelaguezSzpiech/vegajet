#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_lin_qk_sim.py OLD NEW KERNEL BLOCK [CASE...]   vj_hy41_lin_qk against another form of it: same bits, forecast. CASE nh,sparse,pos,qr"""
import struct, sys
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
S = lambda i: 0x100000000000+i*0x10000000000
rng = np.random.default_rng(7)
f32 = lambda n, s=1.: (rng.standard_normal(n)*s).astype(np.float32).view(np.uint8).copy()
def q8s(n):
    w = rng.integers(0, 256, n*4352, dtype=np.uint8); r = w.reshape(-1, 4352)
    r[:, :256] = (rng.random((n, 128))*.01+1e-3).astype(np.float16).view(np.uint8); return w
old, new, name, block, bad = isa.Code(sys.argv[1]), isa.Code(sys.argv[2]), sys.argv[3], int(sys.argv[4]), 0
print('simulator', card.version(), flush=True)
for case in sys.argv[5:] or ['22,0,200,0', '11,1,200,0', '11,1,3001,1']:
    nh, sparse, pos, qr = map(int, case.split(','))
    seg = dict(q_b=q8s(nh*64), k_b=q8s(nh*24), qd=f32(1040, .1), rope=f32(64), part=np.zeros(nh*6400, np.uint8), kv=f32(576), kv_norm=f32(512), cache=np.zeros(8192*1152, np.uint8), qa=f32(1024), qa_norm=f32(1024), qr=np.zeros(4096, np.uint8))
    seg['qd'].view(np.float32)[1024:] = np.abs(seg['qd'].view(np.float32)[1024:])*640
    at = {k: S(i+1) for i, k in enumerate(seg)}
    ka = struct.pack('<11Q4I', *[at[k] if qr or k not in ('qa', 'qa_norm', 'qr') else 0 for k in seg], nh, pos, sparse, 0); assert len(ka) == 104
    res = []
    for c, n, b in ((old, 'vj_hy41_lin_qk', 512), (new, name, block)):
        m = {k: v.copy() for k, v in seg.items()}
        res.append((card.launch(c, n, ka, ((4*nh+1)*b, 1, 1), (b, 1, 1), [(at[k], v) for k, v in m.items()], threads=1, dry=False), m))
    (f, a), (g, z) = res
    ok = all((a[k] == z[k]).all() for k in seg) and a['part'].any() and np.isfinite(a['part'].view(np.float32)).all(); bad += not ok
    print(f'nh {nh} sparse {sparse} qr {qr}: {f["us"]:.2f} -> {g["us"]:.2f} us, dram {f["dram_b"]/1e6:.2f} MB; bits {"PASS" if ok else "FAIL"}', flush=True)
sys.exit(bad != 0)
