#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_lin_sim.py OLD.hsaco NEW.hsaco   vj_hy41_lin_in4 against vj_hy41_lin_in4_w8 on the simulated card: weights of the model file (q_a, kv_a, indexer attn_k), made-up
activations, also with -0, denormals, huge values, inf and NaN. Every byte of memory must be equal, only a NaN may be another NaN."""
import os, struct, sys
sys.path[:0] = ['/srv/dev/projects/irongate/sim', os.path.dirname(os.path.abspath(__file__))]; os.environ['SIM_NOPAUSE'] = '1'
import numpy as np, card, isa
from hy41_ahead_sim import directory
rng = np.random.default_rng(7); m, base, T = directory(); STRIDE = 3072//32*34
def tiles(name, rows):                                    # Q8_0 rows of the file -> records of 64 rows x 64 columns (vj_hy41_q8s_abi.hpp)
    r = np.frombuffer(m, 'u1', rows*STRIDE, base+T[name][2]).reshape(rows//64, 64, 48, 2, 34)
    s = r[..., :2].transpose(0, 2, 1, 3, 4).reshape(rows//64, 48, 256)
    q = r[..., 2:].reshape(rows//64, 64, 48, 4, 16).transpose(0, 2, 3, 1, 4).reshape(rows//64, 48, 4096)
    return np.concatenate([s, q], 2).ravel().copy()
X, D_, QD, W, Y = 0x100000000000, 0x110000000000, 0x120000000000, 0x130000000000, 0x140000000000
def f32(v): return np.asarray(v, 'f4').view('u1').copy()
def page(b): return np.concatenate([b, np.zeros(-len(b) % 4096, 'u1')])
old, new = isa.Code(sys.argv[1]), isa.Code(sys.argv[2]); bad = 0
print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12], flush=True)
for l in (0, 1, 13, 14, 41):
    names = [(f'blk.{l}.attn_q_a.weight', 1024), (f'blk.{l}.attn_kv_a_mqa.weight', 576)]; ik = f'blk.{l}.indexer.attn_k.weight'
    if ik in T: names.append((ik, 128))
    end = np.cumsum([r//64 for _, r in names]); wg = [int(end[i]) if i < len(end) else 0xffffffff for i in range(4)]
    for special in (0, 1):
        x = rng.standard_normal(3072).astype('f4'); x[::97] *= 30
        if special: at = rng.integers(0, 3072, 40); x[at] = rng.choice(np.array([-0., 1e-40, -1e-40, 3e38, 0.], 'f4'), 40); x[77] = np.inf; x[2900] = np.nan
        if special and l in (13, 14): x[~np.isfinite(x)] = 0.; x[np.abs(x) > 1e30] = 0.                # denormals and signed zeros alone, else everything is NaN
        mem = [(X, page(f32(x))), (D_, page(f32(rng.standard_normal(1024)))), (QD, page(f32(rng.standard_normal(2048))))]
        mem += [(W+(i << 32), page(tiles(n, r))) for i, (n, r) in enumerate(names)] + [(Y+(i << 32), page(f32(rng.standard_normal(r+64)))) for i, (n, r) in enumerate(names)]
        w = [W+(i << 32) if i < len(names) else 0 for i in range(4)]; y = [Y+(i << 32) if i < len(names) else 0 for i in range(4)]
        ka = struct.pack('<Q2I4I8Q2Q', X, len(names), 0, *wg, *w, *y, D_, QD)      # LinInKA
        def run(c, wgs):
            s = [(v, b.copy()) for v, b in mem]; r = card.launch(c, next(k for k in c.kd if k.startswith('vj_hy41_lin_in4')), ka, (int(end[-1])*wgs, 1, 1), (wgs, 1, 1), s, threads=4, dry=False); return s, r['us']
        (a, ta), (b, tb) = run(old, 256), run(new, 512); d = nan = wrote = 0
        for (v, p), (_, q), (_, z) in zip(a, b, mem):
            wrote += int((p != z).sum()); p, q = p.view('u4'), q.view('u4'); at = np.flatnonzero(p != q); both = np.isnan(p.view('f4')[at]) & np.isnan(q.view('f4')[at]); nan += int(both.sum()); d += int((~both).sum())
        ok = d == 0 and wrote > 4*64*int(end[-1])*.9; bad += not ok
        print(f'layer {l} {len(names)} matrices, special values {special}: {wrote} bytes written, {d} words different, {nan} NaN with another payload | {ta:.2f} -> {tb:.2f} us', 'EQUAL' if ok else 'DIFFERENT', flush=True)
print('FAIL' if bad else 'PASS')
