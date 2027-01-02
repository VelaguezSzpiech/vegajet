#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_last_sim.py DUMP MODDIR NEW.hsaco [time | bits]   vj_hy41_split_first2 + vj_hy41_split_pick2 against vj_hy41_split_last on the simulated card.
DUMP: HY41_DUMP of tests/test_hy41_real_arms.cpp. Weights of the model file, made-up activations, the peers' cells computed from the same weights and there from the start.
bits: every byte of memory but this card's own box must be equal; also equal keys, a cell that never comes (short limit is not possible: skipped) and an earlier failure."""
import json, collections, glob, os, struct, sys
sys.path[:0] = ['/srv/dev/projects/hy41-flash/ffn/work/cold/sim', '/srv/dev/projects/hy41-flash/ffn/trips/tools']; pass
import numpy as np, card, isa
from hy41_ahead_sim import directory
dump, mod, new = sys.argv[1:4]; mode = sys.argv[4] if len(sys.argv) > 4 else 'bits'
F, P, N = isa.Code(mod+'/vj_hy41_split_first2.hsaco'), isa.Code(mod+'/vj_hy41_split_pick2.hsaco'), isa.Code(new)
MEM, RUN = collections.defaultdict(list), {}
for s in open(dump):
    p = s.split()
    if p[0] == 'MEM': MEM[int(p[1])].append((int(p[2]), int(p[3])))
    elif p[3] in ('vj_hy41_split_first2', 'vj_hy41_split_pick2'): RUN[int(p[1]), int(p[2]), p[3][14:]] = (int(p[5]), bytes.fromhex(p[8]))
m, base, T = directory(); ROUTER, U = [(0, 168), (168, 168), (336, 176)], [(0, 520), (520, 520), (1040, 496)]; BOX = 4176; SEG = '<QQQIIIII'
raw = lambda n, a, k, st: np.frombuffer(m, 'u1', k*st, base+T[n][2]+a*st)
def pack(r): r = r.reshape(-1, 96, 34); return np.concatenate([r[:, :, 2:].reshape(len(r), -1), r[:, :, :2].reshape(len(r), -1)], 1)
def bf16(l, a, k): v = raw(f'blk.{l}.ffn_gate_inp.weight', a, k, 12288).view('u4').astype('u8'); return ((v+0x7fff+(v >> 16 & 1)) >> 16).astype('u2')
def deq(l, a, k): r = raw(f'blk.{l}.ffn_routed_down.weight', a, k, 3264).reshape(k, 96, 34); return (r[..., :2].copy().view('f2').astype('f4')*r[..., 2:].copy().view('i1')).reshape(k, 3072)
def cells(v, tag):                                     # blocks of 8 rows -> 3 cells
    b = np.zeros((len(v)//8, 9), 'f4'); b[:, :8] = v.reshape(-1, 8); u = b.reshape(-1, 3).view('u4').astype('u8'); M = 0xffffffff; a, b, c = u.T
    x = a ^ ((b << 7 | b >> 25) & M) ^ ((c << 13 | c >> 19) & M); k = tag << 16 | (x ^ x >> 16) & 0xffff
    return np.concatenate([u, k[:, None]], 1).astype('u4').view('u1').ravel()
def case(c, l, seed, ties=False, fail=False):
    rng = np.random.default_rng(seed); g, fk = RUN[c, l, 'first2']; _, pk = RUN[c, l, 'pick2']; S = [struct.unpack_from(SEG, fk, 48*i) for i in range(3)]
    tx = struct.unpack_from('<2Q', fk, 200); tag, = struct.unpack_from('<I', fk, 216); K = struct.unpack_from('<12Q3If2I', pk); rx = K[2:4]; pe = [q for q in range(3) if q != c]; box = rx[0]-pe[0]*BOX
    own = sorted(MEM[c]); st = [a for a, _ in own]; mem = {}
    def put(at, d):
        i = np.searchsorted(st, at, 'right')-1; a, n = own[i]; assert a <= at and at+len(d) <= a+n
        mem.setdefault(a, np.zeros((n+4095) & ~4095, 'u1'))[at-a:at-a+len(d)] = d
    x = rng.standard_normal(3072).astype('f4')*.7; x[::97] *= 8; x *= not ties; by = lambda v: np.ascontiguousarray(v).view('u1').ravel()
    put(S[0][1], by(x)); put(S[0][0], by(bf16(l, *ROUTER[c]))); put(S[1][0], by(pack(raw(f'blk.{l}.ffn_routed_down.weight', *U[c], 3264))))
    gu = [pack(raw(f'blk.{l}.{n}.weight', 512*c, 512, 3264)) for n in ('ffn_gate_shexp', 'ffn_up_shexp')]; z = np.stack(gu, 1).ravel()
    put(S[2][0], z)
    bias = np.frombuffer(m, 'f4', 512, base+T[[n for n in T if n.startswith(f'blk.{l}.') and 'exp_probs_b' in n][0]][2]).copy()
    if ties: bias[:] = np.arange(512)//7 % 5*.1
    put(K[5], by(bias)); put(K[4], by(np.array([1 if fail else 0], 'u4')))
    for a, n in ((K[0], 2048), (K[1], 6144), (K[6], 64), (K[7], 64), (K[8], 16*32), (S[2][2], 2048)): put(a, rng.integers(1, 255, n, dtype='u1'))
    for i, q in enumerate(pe):
        lo = (bf16(l, *ROUTER[q]).astype('u4') << 16).view('f4').reshape(-1, 3072).astype('f8') @ x
        put(rx[i], np.concatenate([cells(lo.astype('f4'), tag), cells((deq(l, *U[q]).astype('f8') @ x).astype('f4'), tag)]))
    for t in tx: mem.setdefault(int(t) & ~4095, np.zeros(1 << 16, 'u1'))
    mem = sorted(mem.items()); return g, fk, pk, S, tx, tag, K, box, mem
def newka(S, tx, box, K, tag, abi, grid):
    e0 = S[0][3]*8//grid[0]//8; e1 = e0+S[1][3]//grid[1]; q, rem = divmod(512, grid[2])
    return struct.pack('<18Q3If12I', S[0][1], S[0][0], S[1][0], S[2][0], S[0][2], S[1][2], S[2][2], *tx, box, *K[4:16], e0, e1, e1+grid[2], *grid[:2], q, rem, S[0][3], S[1][3], K[16], tag, abi), e1+grid[2]+1
def go(code, name, ka, n, wg, mem, **o): return card.launch(code, name, ka, (n*wg, 1, 1), (wg, 1, 1), mem, threads=1, par=json.loads(os.environ.get('LS_PAR', '{}')), **o)
GRID = [tuple(map(int, os.environ.get('GRID', '4,8,103').split(',')))]
ka_e1 = lambda k: struct.unpack_from('<I', k, 18*8+5*4)[0]
print('simulator', open('/srv/dev/projects/hy41-flash/ffn/work/cold/sim/VERSIONS').read().strip().split('\n')[-1][:12], flush=True); wrong = 0
for c, l in ([(0, 14), (1, 14), (2, 14)] if mode == 'time' else [(0, 1), (1, 14), (2, 41), (0, 30), (2, 14)]):
    for kind in (('real',) if mode == 'time' else ('real', 'ties', 'fail')):
        g, fk, pk, S, tx, tag, K, box, mem = case(c, l, 5, kind == 'ties', kind == 'fail'); abi, = struct.unpack_from('<I', fk, 196)
        a = [(v, b.copy()) for v, b in mem]; dry = mode == 'time'
        t0 = go(F, 'vj_hy41_split_first2', fk, g, 192, a, dry=False)['us']; t1 = go(P, 'vj_hy41_split_pick2', pk, 1, 512, a, dry=False)['us']
        for grid in GRID:
            ka, n = newka(S, tx, box, K, tag, abi, grid); b = [(v, z.copy()) for v, z in mem]
            os.environ['SIM_TL'] = tl = os.environ.get('TMPDIR', '/tmp')+'/last_tl'; f = go(N, next(iter(N.kd)), ka, n, 192, b, dry=False); del os.environ['SIM_TL']; e = collections.defaultdict(float)
            for q in glob.glob(tl+'.*'):
                for z in open(q): w = z.split(); e[int(w[0])] = max(e[int(w[0])], float(w[3])/1725)
                os.replace(q, os.environ.get('KEEP','/tmp')+'/last.'+str(c))
            r = S[0][3]//grid[0]; d = wrote = 0
            for (v, p), (_, q), (_, z) in zip(a, b, mem):
                wrote += int((p != z).sum()); at = np.flatnonzero(p != q); at = at[(at+v < box+c*BOX) | (at+v >= box+(c+1)*BOX)]; d += len(at)
            wrong += bool(d)
            if d and os.environ.get('SHOW'):
                for (v, p), (_, q) in zip(a, b):
                    at = np.flatnonzero(p != q); at = at[(at+v < box+c*BOX) | (at+v >= box+(c+1)*BOX)]
                    for i in at[:1]: j = i//4*4; w = (at//4*4); print('  seg %x len %d ids %x wt %x slots %x: words %s old %s new %s' % (v, len(p), K[6], K[7], K[8], [hex(v+z) for z in np.unique(w)[:8]], p[j:j+32].view('u4'), q[j:j+32].view('u4')))
            ids = next(z[K[6]-v:K[6]-v+64].view('u4') for v, z in b if v <= K[6] < v+len(z))
            print(f'card {c} layer {l} {kind}: {t0:.2f} + {t1:.2f} -> {f["us"]:.2f} us, grid {grid} {n} groups, {f["at_once"]:.0f} a unit, vgpr {f["vgpr"]} | sent {max(e[i] for i in range(ka_e1(ka))):.2f} (router {max(e[i] for i in range(r)):.2f}), others end {max(e[i] for i in range(r, n-1)):.1f}, choice ends {e[n-1]:.1f} | {wrote} bytes written, {d} different, experts {list(map(int, ids[:4]))}', 'EQUAL' if not d else 'DIFFERENT', flush=True)
print('FAIL' if wrong else 'PASS')
