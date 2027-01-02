#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_ffnout_sim.py MODULE KERNEL [ROWS_PER_GROUP]   ffn_out (3072 x 2048 Q8) for 4 rows on the simulated card: vj_hy41_rows_lane8_k4 or a one-pass form. PAR = simulator parameters."""
import json, os, struct, sys
sys.path.insert(0, os.environ.get('PLAIN_SIM', '/srv/dev/projects/irongate/sim')); os.environ.setdefault('SIM_NOPAUSE', '1')
import numpy as np, card, isa
W, X, Y = 1 << 40, 2 << 40, 3 << 40
def launch(mod, name, rows=0, k=4, mem=None, dry=True, par=None):
    mem = mem or [(W, np.zeros(3072*2176, 'u1')), (X, np.ones(4*2048, 'f4').view('u1')), (Y, np.zeros(4*3072*4, 'u1'))]
    walk = 'walk' in name; g = -(-3072//rows) if walk else 48; wg = 128 if walk else 512
    ka = struct.pack('<7Q', W, 0, 0, Y, 0, 0, X)+struct.pack('<14I', g, g, g, 3072, 0, 0, 0, rows, 0, 0, 3072 if walk else 0, 0, 1, 2048)
    return card.launch(isa.Code(mod), name, ka, (g*wg, 1, 1), (wg, 1, 1), mem, threads=4, dry=dry, par=par or json.loads(os.environ.get('PAR', '{}')))
def real(layer, share):
    from hy41_ahead_sim import directory
    m, b, T = directory(); raw = lambda n, bl: np.frombuffer(m, 'u1', 3072*bl*34, b+T[f'blk.{layer}.{n}.weight'][2]).reshape(3072, bl, 34)
    r = np.concatenate([raw('ffn_routed_up', 48), raw('ffn_down_shexp', 48)[:, 16*share:16*share+16]], 1); return np.concatenate([r[:, :, 2:].reshape(3072, -1), r[:, :, :2].reshape(3072, -1)], 1).ravel().copy()
if __name__ == '__main__':
    if sys.argv[1] == 'bits':                            # bits OLD NEW2 NEW3 NEW4: OLD holds lane8_k4 (k = 4), for 2 and 3 rows the first rows of it
        bad = 0; rng = np.random.default_rng(7); print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12])
        for layer, share, special in ((1, 0, 0), (14, 1, 0), (41, 2, 0), (14, 0, 1)):
            w = real(layer, share); x = rng.standard_normal(8192).astype('f4')
            if special: x[rng.integers(0, 8192, 900)] = rng.choice(np.array([-0., 1e-41, -1e-41], 'f4'), 900); x[3*2048+5] = np.nan; x[2*2048+1700] = np.inf
            def go(mod, name, k):
                y = np.full(4*3072*4, 0xee, 'u1'); q = launch(mod, name, 0, k, [(W, w), (X, x.view('u1')), (Y, y)], False); return y, q['us']
            a, t = go(sys.argv[2], 'vj_hy41_rows_lane8_k4', 4)
            for k in (2, 3, 4):
                b, u = go(sys.argv[1+k], f'vj_hy41_rows_lane8t_k{k}', k); n = k*12288; nan = np.isnan(a[:n].view('f4')) & np.isnan(b[:n].view('f4')); d = int(((a[:n].view('u4') != b[:n].view('u4')) & ~nan).sum()); ok = d == 0 and (b[n:] == 0xee).all(); bad += not ok
                print(f'layer {layer} share {share} special {special} k={k}: {n//4} values, {d} different, {int(nan.sum())} NaN in both, {u:.2f} us (lane8_k4 {t:.2f})', 'EQUAL' if ok else 'DIFFERENT', flush=True)
        print('PASS' if not bad else 'FAIL'); sys.exit(bad != 0)
    for r in map(int, (sys.argv[3] if len(sys.argv) > 3 else '0').split(',')):
        q = launch(sys.argv[1], sys.argv[2], r); print(sys.argv[2], 'rows a group', r, '%.2f us | L2 %.1f MB, card memory %.1f MB, %d k instructions, %.1f waves a SIMD, vgpr %d' % (q['us'], q['l2_b']/1e6, q['dram_b']/1e6, q['instr']/1e3, q['waves_simd'], q['vgpr']))
