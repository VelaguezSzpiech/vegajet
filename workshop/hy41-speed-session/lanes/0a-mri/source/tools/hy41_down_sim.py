#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_down_sim.py [ROWS] MODULE:KERNEL:LAYER...   expert down for several rows on the simulated card, recorded routes (layer 24 IQ4_XS, 12 IQ3_S, 5 IQ3_XXS).
Time, balance of the groups, then one hardware part at a time. WHAT=0: only the time. The list is that of dr_list (vj_hy41_down_rows_abi.hpp); weights are zero, bits: hy41_down_rows_probe."""
import collections, os, struct, sys
sys.path.insert(0, '/srv/dev/projects/irongate/sim'); os.environ.setdefault('SIM_NOPAUSE', '1')
import numpy as np, card, isa
W, L, X, B, P, D, Y = [(i+1) << 40 for i in range(7)]
def routes(layer):
    b = open(f'/srv/dev-bulk/builds/hy41/ffn/rows/down{layer}.bin', 'rb'); b.read(4); _, bb, n = struct.unpack('3I', b.read(12)); names = [(b.read(16).strip(b'\0'), struct.unpack('Q', b.read(8))[0]) for _ in range(n)]
    d = {k: b.read(v) if k != b'raw' else None for k, v in names}; ex = np.frombuffer(d[b'experts'], 'u4'); return bb, len(ex), np.searchsorted(ex, np.frombuffer(d[b'ids'], 'u4').reshape(4, 16))
def dr_list(ids, k):
    pos = collections.OrderedDict()
    for r in range(k):
        for s in range(16): pos.setdefault(int(ids[r][s]), []).append(r << 4 | s)
    e = sorted(pos.items(), key=lambda q: -len(q[1])); c = [sum(len(p) >= i for _, p in e) for i in (1, 2, 3, 4)]; w = [c[0] | c[1] << 8 | c[2] << 16 | c[3] << 24, k]
    for i, p in e: w += [i, sum((p[j] if j < len(p) else p[0]) << 8*j for j in range(4))]
    return np.array(w + [0]*(130-len(w)), 'u4'), c
def launch(mod, name, layer, k=4, par=None, save=None, groups=60, wg=1024):
    bb, n, ids = routes(layer); l, c = dr_list(ids, k); stride = 1536*2*bb; z = lambda b: np.zeros(b, 'u1')
    mem = [(W, z((n+1)*stride)), (L, l.view('u1').copy()), (X, z(64*2048)), (B, z(256)), (P, z(48*64*8*256)), (D, z(192)), (Y, z(8*1536*4))]
    ka = struct.pack('<7Q4I', W, L, X, B, P, D, Y, stride, 1536, k, 0x44524f57)
    return card.launch(isa.Code(mod), name, ka, (groups*wg, 1, 1), (wg, 1, 1), mem, threads=4, par=par, save=save), c
WHAT = {'card memory x10': dict(dram=5600), 'level 2 x10': dict(l2=12000), 'level 1 x4': dict(l1=256), 'memory latency low': dict(lat_dram=60, lat_l2=50, lat_l1=40), 'scalar low': dict(lat_sm=4, lat_sm_miss=8),
        'arithmetic half': dict(valu_cost=.5, valu_gap=0), 'group memory fast': dict(lds_gap=0, lat_lds=4), 'code latency 0': dict(fetch=0), 'all memory': dict(dram=5600, l2=12000, l1=256, lat_dram=60, lat_l2=50, lat_l1=40, lat_sm=4, lat_sm_miss=8)}
if __name__ == '__main__':
    a = sys.argv[1:]; k = int(a.pop(0)) if a[0].isdigit() else 4
    for q in a:
        m, n, *r = q.split(':'); t = os.environ.get('TMPDIR', '/tmp')+f'/down{os.getpid()}.save'; g = [int(v) for v in r[1:]] or [60, 1024]; o, c = launch(m, n, int(r[0]), k, save=t, groups=g[0], wg=g[1])
        print(f'{n} layer {r[0]} k={k} experts {c}: {o["us"]:.2f} us | '+' '.join(f'{x} {y:.3g}' for x, y in o.items() if x != 'us'), flush=True)
        if os.environ.get('WHAT', '1') == '1':
            s = card.Stored(t); print('   '+' | '.join(f'{w} {x["us"]:.2f}' for w, x in zip(WHAT, s.play(list(WHAT.values()), 4))), flush=True)
        os.path.exists(t) and os.remove(t)
