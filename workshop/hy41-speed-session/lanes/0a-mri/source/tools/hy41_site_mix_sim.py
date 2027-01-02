#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_site_mix_sim.py BASE.hsaco NEW.hsaco[,..] [quick]   One-row mixing sites with lines (vj_hy41_site4_send64, _duo, _mix) on the simulated card with real weights, all three cards.
As hy41_site_rows_sim.py: what the peers send is written down beforehand, a mix build gets sums for the columns of site_mix_hub. Every byte of streams, input and factors of the next half, partial
and status must equal BASE, and every line a card sends must be the one its receiver was given. Special values: -0, denormals, infinities and NaN in the parts."""
import os, struct, sys
sys.path.insert(0, os.environ.get('PLAIN_SIM', '/srv/dev/projects/irongate/sim'))
import numpy as np
import card, isa
from hy41_ahead_sim import directory
from hy41_site_sim import lines, K
LINE = 13312; BOX = 16384; HALF = 8*BOX
m, base_at, T = directory()
def w(name):
    k = next(k for k in T if k in (name, name+'.weight')); d, t, o = T[k]; assert t == 0, k; return np.frombuffer(m, '<f4', int(np.prod(d)), base_at+o)
def site(layer, ffn):
    a, b, l2 = ('post_attention_norm', 'ffn_norm', layer) if ffn else ('post_ffw_norm', 'attn_norm', layer+1); h = 'ffn' if ffn else 'attn'
    return w(f'blk.{layer}.{a}'), w(f'blk.{l2}.{b}'), w(f'blk.{l2}.hc_{h}_fn').reshape(8, 4, K), w(f'blk.{l2}.hc_{h}_scale'), w(f'blk.{l2}.hc_{h}_base')
by = lambda a: np.ascontiguousarray(a).reshape(-1).view('u1').copy(); f4 = lambda a: np.ascontiguousarray(a).astype('<f4'); at = lambda i: (1 << 40)+(i << 28); hub = lambda wave: 0 if wave < 2 else 2 if wave >= 14 else 3
def sent(P, M, src, dst, tag, relay):
    """What card src writes into the boxes of card dst: M rows x 208 lines, and which bytes."""
    out = np.zeros((M, 16, 832), 'u1'); there = np.zeros_like(out)
    for r in range(M):
        part = lines(P[src, r], tag).reshape(16, -1).view('u1')
        if relay:
            with np.errstate(all='ignore'): total = lines(((P[0, r]+P[1, r])+P[2, r]).astype('<f4'), tag | 65536).reshape(16, -1).view('u1')
        for v in range(16):
            if not relay or hub(v) in (dst, 3): out[r, v] = part[v]; there[r, v] = 1
            elif hub(v) == src: out[r, v] = total[v]; there[r, v] = 1
    return out, there
def main():
    quick = 'quick' in sys.argv; news = sys.argv[2].split(','); codes = [isa.Code(p) for p in [sys.argv[1]]+news]; relay = ['mix' in next(iter(c.kd)) for c in codes]; g = np.random.default_rng(5); ok = True; n = 0; us = {}
    places = ((14, True),) if quick else ((0, True), (3, False), (14, True), (24, False), (41, True))
    for layer, ffn in places:
        pn, nn, fn, scale, base = site(layer, ffn)
        for M in (1,):
            for kind in (('plain',) if quick or layer != 14 else ('plain', 'special', 'nonfinite', 'failed')):
                tag, stag = (int(x) for x in g.integers(1, 65536, 2)); P = f4(g.normal(size=(3, M, 3, 1024))); S = f4(g.normal(size=(M, 4, K))*3); post = f4(g.random((M, 4))*1.5+.2)
                if kind == 'special':                    # signed zeros, denormals and cancellation
                    P[:, 0, :, ::7] = -0.0; P[:, 0, 1, 1::7] = np.float32(1e-41); P[0, 0, 2, 2::7] = -P[1, 0, 2, 2::7]
                if kind == 'nonfinite':                  # M is always one; keep the finite case separate
                    P[1, 0, 0, 5] = np.inf; P[2, 0, 0, 900] = np.nan
                    P[0, 0, 1, 60] = np.inf; P[1, 0, 1, 60] = -np.inf
                for me in range(3):
                    out = []
                    for q, c in enumerate(codes):
                        peers = [p for p in range(3) if p != me]; st = np.zeros(4, 'u1'); st[0] = kind == 'failed'
                        rx = {p: np.zeros(BOX+LINE, 'u1') for p in peers}; tx = {p: np.zeros(BOX+LINE, 'u1') for p in peers}
                        if kind != 'failed':
                            for p in peers:
                                d, _ = sent(P, M, p, me, tag, relay[q])
                                for r in range(M): rx[p][BOX:BOX+LINE] = d[r].reshape(-1)
                        mem = [by(P[me]), by(S), by(pn), by(post), by(f4(fn.transpose(0, 2, 1))), by(scale), by(base), by(nn), np.zeros(4*K*M, 'u1'), st, np.zeros(1408*M, 'u1')]+[tx[p] for p in peers]+[rx[p] for p in peers]
                        a = [at(i) for i in range(len(mem))]; T3 = [0, 0, 0]; R3 = [0, 0, 0]
                        for j, p in enumerate(peers): T3[p] = a[11+j]; R3[p] = a[13+j]
                        ka = struct.pack('<7Q2I', *T3, *R3, a[9], me, tag)+struct.pack('<9Q4I', *a[:9], M, 8, 0, 0)+struct.pack('<Q2I', a[10], stag, 0); assert len(ka) == 168
                        if os.environ.get('RTL') and q == len(codes)-1 and me == int(os.environ['RTL']): os.environ['SIM_TL'] = os.environ['RTLF']; os.environ.setdefault('SIM_TLW', '0')
                        f = card.launch(c, next(iter(c.kd)), ka, (M*12*256, 1, 1), (256, 1, 1), list(zip(a, mem)), threads=int(os.environ.get('SIMT', '4')), dry=False)
                        os.environ.pop('SIM_TL', None)
                        if kind == 'plain': us.setdefault((q, M, me), []).append(f['us'])
                        if f.get('warnings'): ok = False; print('FAIL warning', f['warnings'])
                        out.append([mem[i].tobytes() for i in range(10)]); n += 1
                        if kind == 'failed' and relay[q]: pass                  # a card that already failed adds nothing up; the receivers' time limit is the wait model's part
                        else:
                            for p in peers:
                                d, there = sent(P, M, me, p, tag, relay[q])
                                for r in range(M):
                                    have = tx[p][BOX:BOX+LINE]; e = d[r].reshape(-1)
                                    if have.tobytes() != e.tobytes(): ok = False; bad = np.flatnonzero(have != e); print(f'FAIL lines {os.path.basename(([sys.argv[1]]+news)[q])} layer {layer} M {M} {kind} card {me} -> {p} row {r}: {len(bad)} bytes, first {bad[0]}')
                                if tx[p][:BOX].any(): ok = False; print('FAIL cells written')
                        if q and out[0] != out[q]: ok = False; print(f'FAIL {news[q-1][-28:]} layer {layer} {ffn} M {M} {kind} card {me}: buffers', [i for i, (x, y) in enumerate(zip(out[0], out[q])) if x != y])
    print(f'simulator {card.VERSION}: {n} launches, {len(places)} places with real weights, one row, three cards: every byte equal to {os.path.basename(sys.argv[1])}, every line as its receiver expects it' if ok else 'not equal')
    for (q, M, me), v in sorted(us.items()): print(f'  {os.path.basename(([sys.argv[1]]+news)[q]):28} rows {M} card {me}: {np.median(v):6.2f} us with everything already there')
    print('PASS' if ok else 'FAIL')
    if not ok: raise SystemExit(1)
if __name__ == '__main__': main()
