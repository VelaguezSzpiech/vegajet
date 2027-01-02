#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_site_next_sim.py SITE.hsaco LIN.hsaco NEW.hsaco [cases]   vj_hy41_site_in4 against today's two launches (site, then vj_hy41_lin_in4) on the simulated card: real weights of the site,
random bytes as weights of the product, all three cards' parts, 25 and 27 groups. Every buffer has exactly its size. All memory but the sums between the groups must be equal byte for byte.
Times are with the lines of the other cards already there; the gap between two launches is not in the sum of the two."""
import os, struct, sys
sys.path.insert(0, os.environ.get('PLAIN_SIM', '/srv/dev/projects/irongate/sim')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import card, isa
from hy41_site_sim import K
from hy41_site_mix_sim import site, sent
REC = 4352; f4 = lambda a: np.ascontiguousarray(a).astype('<f4'); at = lambda i: (1 << 40)+(i << 28); by = lambda a: np.ascontiguousarray(a).reshape(-1).view('u1').copy()
codes = [isa.Code(p) for p in sys.argv[1:4]]; relay = "mix" in next(iter(codes[0].kd));  # vj_hy41_site_in4 carries the exchange of the mix site
g = np.random.default_rng(5); ok = True; T = []
CASES = [(3, False, (16, 9)), (14, False, (16, 9)), (0, True, (16, 9, 2)), (33, False, (16, 9)), (40, False, (16, 9, 2))][:int(sys.argv[4]) if len(sys.argv) > 4 else 5]
def recs(tiles):
    w = g.integers(0, 256, (tiles*48, REC), dtype=np.uint8); w[:, :256] = (g.random((tiles*48, 128))*.02+1e-3).astype('<f2').view('u1').reshape(-1, 256); return w.reshape(-1)
for layer, ffn, tiles in CASES:
    pn, nn, fn, scale, base = site(layer, ffn); W = [recs(t) for t in tiles]; D = f4(g.random(1024)+.5)
    for me in range(3) if layer == 3 else (layer % 3,):
        for broken in (0, 1) if layer == 3 and me == 0 else (0,):
            tag, stag = int(g.integers(1, 65536)), int(g.integers(1, 65536)); P = f4(g.normal(size=(3, K))); S = f4(g.normal(size=(4, K))*3); post = f4(g.random(4)*1.5+.2); got = []; us = []
            for new in (0, 1):
                st = np.zeros(4, 'u1'); st[0] = broken; box = [np.zeros(16384+13312, 'u1') for _ in range(6)]
                if not broken:
                    for p in range(3):
                        if p != me: box[3+p][16384:] = sent(P[:, None], 1, p, me, tag, relay)[0].reshape(-1)
                sync = np.zeros(1408+64, 'u1')
                mem = [by(P[me]), by(S), by(pn), by(post), by(f4(fn.transpose(0, 2, 1))), by(scale), by(base), by(nn), np.zeros(4*K, 'u1'), st, sync]+box+[by(D), np.zeros(4*(1024+16), 'u1')]+[w.copy() for w in W]+[np.zeros(t*256, 'u1') for t in tiles]
                a = [at(i) for i in range(len(mem))]; tx = [0 if p == me else a[11+p] for p in range(3)]; rx = [0 if p == me else a[14+p] for p in range(3)]; n = len(tiles)
                sk = struct.pack('<7Q2I', *tx, *rx, a[9], me, tag)+struct.pack('<9Q4I', *a[:9], 1, 8, 0, 0)+struct.pack('<Q2I', a[10], stag, 0); w4 = (a[19:19+n]+[0]*4)[:4]; y4 = (a[19+n:19+2*n]+[0]*4)[:4]; e = np.cumsum(tiles); seg = list(zip(a, mem))
                run = lambda c, ka, groups: card.launch(c, k, ka, (groups*256, 1, 1), (256, 1, 1), seg, threads=int(os.environ.get("SIMT", "1")), dry=False)
                if new:
                    k = 'vj_hy41_site_in4'; ka = sk+struct.pack('<8Q', *w4, *y4)+bytes([*e]+[255]*(4-n))+struct.pack('<I2Q', n, a[17], a[18]); assert len(ka) == 256; f = [run(codes[2], ka, 12+int(e[-1]))]
                else:
                    k = next(iter(codes[0].kd)); f = [run(codes[0], sk, 12)]; k = 'vj_hy41_lin_in4'
                    ka = struct.pack('<Q2I4I8Q2Q', a[8], n, 0, *[int(x) for x in e], *[0xffffffff]*(4-n), *w4, *y4, a[17], a[18]); assert len(ka) == 112; f.append(run(codes[1], ka, int(e[-1])))
                us.append([x['us'] for x in f]); [print('WARNING', x['warnings']) for x in f if x.get('warnings')]
                if not broken:
                    for p in range(3):
                        if p != me and box[p][16384:].tobytes() != sent(P[:, None], 1, me, p, tag, relay)[0].tobytes(): ok = False; print('FAIL lines to card', p, 'new' if new else 'base')
                got.append([m.tobytes() for i, m in enumerate(mem) if i != 10 and not (broken and i >= 18)])
            same = got[0] == got[1]; ok &= same; T.append((sum(us[0]), us[1][0]))
            print(f'layer {layer} card {me} groups {int(e[-1])}{" after a failure" if broken else ""}: {us[0][0]:.2f} + {us[0][1]:.2f} -> {us[1][0]:.2f} us, {"equal" if same else "DIFFERENT "+str([i for i, (x, y) in enumerate(zip(*got)) if x != y])}', flush=True)
print(f'simulator {card.VERSION}: {"PASS" if ok else "FAIL"}, two launches {np.median([t[0] for t in T]):.2f} -> one {np.median([t[1] for t in T]):.2f} us')
