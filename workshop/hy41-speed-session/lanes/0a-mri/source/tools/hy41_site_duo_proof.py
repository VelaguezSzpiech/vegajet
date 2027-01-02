#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_site_duo_proof.py BASE.hsaco NEW.hsaco   vj_hy41_site4_send64_duo against vj_hy41_site4_send64 on the simulated card with the real weights of the mixing sites: every layer named below, both
sites, all three cards' parts, three sizes of values, and after an earlier failure. Every buffer has exactly its size, so any access beside it ends the run. All memory but the sums between the groups
(k.sync, whose order inside is its own) must be equal byte for byte; streams, input and factors of the next half are checked in double precision too. PASS or FAIL."""
import os, struct, sys
sys.path.insert(0, os.environ.get('PLAIN_SIM', '/srv/dev/projects/irongate/sim'))
import numpy as np
import card, isa
from hy41_ahead_sim import directory
from hy41_site_sim import lines, ref, K
m, base_at, T = directory()
def w(name):
    k = next(k for k in T if k in (name, name+'.weight')); d, t, o = T[k]; assert t == 0, k; return np.frombuffer(m, '<f4', int(np.prod(d)), base_at+o)
def site(layer, ffn):
    a, b, l2 = ('post_attention_norm', 'ffn_norm', layer) if ffn else ('post_ffw_norm', 'attn_norm', layer+1); h = 'ffn' if ffn else 'attn'
    return w(f'blk.{layer}.{a}'), w(f'blk.{l2}.{b}'), w(f'blk.{l2}.hc_{h}_fn').reshape(8, 4, K), w(f'blk.{l2}.hc_{h}_scale'), w(f'blk.{l2}.hc_{h}_base')
codes = [isa.Code(p) for p in sys.argv[1:3]]; g = np.random.default_rng(11); f4 = lambda a: np.ascontiguousarray(a).astype('<f4'); at = lambda i: (1 << 40)+(i << 28); by = lambda a: np.ascontiguousarray(a).reshape(-1).view('u1').copy()
ok = True; cases = 0; worst = 0.; us = [[], []]
for layer, ffn in ((0, True), (3, True), (3, False), (9, True), (14, True), (14, False), (24, True), (33, False), (40, True), (40, False), (41, True)):
    pn, nn, fn, scale, base = site(layer, ffn)
    for me in range(3):
        for size, broken in ((1., 0), (30., 0), (1e-3, 0), (1., 1)) if me == layer % 3 else ((1., 0),):
            tag = int(g.integers(1, 65536)); stag = int(g.integers(1, 65536)); P = f4(g.normal(size=(3, K))*size); S = f4(g.normal(size=(4, K))*3*size); post = f4(g.random(4)*1.5+.2); X, O, PO = ref(P, S, post, pn, fn, scale, base, nn); out = []
            for q, c in enumerate(codes):
                st = np.zeros(4, 'u1'); st[0] = broken; box = [np.zeros(16384+13312, 'u1') for _ in range(6)]
                if not broken:
                    for p in range(3):
                        if p != me: box[3+p][16384:] = by(lines(P[p], tag))
                mem = [by(P[me]), by(S), by(pn), by(post), by(f4(fn.transpose(0, 2, 1))), by(scale), by(base), by(nn), np.zeros(4*K, 'u1'), st, np.zeros(1408, 'u1')]+box; a = [at(i) for i in range(len(mem))]
                tx = [0 if p == me else a[11+p] for p in range(3)]; rx = [0 if p == me else a[14+p] for p in range(3)]
                ka = struct.pack('<7Q2I', *tx, *rx, a[9], me, tag)+struct.pack('<9Q4I', a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], 1, 8, 0, 0)+struct.pack('<Q2I', a[10], stag, 0); assert len(ka) == 168
                f = card.launch(c, next(iter(c.kd)), ka, (12*256, 1, 1), (256, 1, 1), list(zip(a, mem)), threads=2, dry=False); us[q] += [f['us']] if not broken else []
                if f.get('warnings'): ok = False; print('FAIL warning', f['warnings'])
                out.append([mem[i].tobytes() for i in range(len(mem)) if i != 10])
                if q and not broken:
                    fl = lambda i, n: mem[i][:4*n].view('<f4').astype('f8'); worst = max(worst, *(np.linalg.norm(o-r.reshape(-1))/np.linalg.norm(r) for o, r in ((fl(1, 4*K), X), (fl(8, K), O), (fl(3, 4), PO))))
            cases += 1
            if out[0] != out[1]: ok = False; print(f'FAIL layer {layer} {"ffn" if ffn else "attn"} card {me} size {size} broken {broken}: buffers', [i for i, (x, y) in enumerate(zip(*out)) if x != y])
print(f'simulator {card.VERSION}: {cases} sites with real weights, 11 places, 3 cards: every byte equal to {os.path.basename(sys.argv[1])}, worst relL2 against double {worst:.1e}, no access outside the buffers' if ok else 'not equal')
print(f'time with the lines already there, median: {np.median(us[0]):.2f} -> {np.median(us[1]):.2f} us (repeated polls between the groups included, they vary with the run)'); print('PASS' if ok and worst < 1e-6 else 'FAIL')
