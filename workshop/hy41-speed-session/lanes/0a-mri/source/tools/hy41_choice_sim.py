#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_choice_sim.py OLD.hsaco NEW.hsaco [SEEDS]   only the last group of vj_hy41_split_last (the choice of experts) against vj_hy41_split_last_t on the simulated card:
made-up cells of all three cards, every byte of memory compared. Contents: spread keys, few levels (equal keys), all equal, one list ahead, keys that rise or fall with the number,
no numbers, infinities; an earlier failure; one cell lost, torn or with the tag before (copies of both modules with a limit of 0 ticks)."""
import os, struct, sys, tempfile
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 3; BOX = 4176; R = [(0, 168), (168, 168), (336, 176)]; U = [520, 520, 496]
def short(p, d):
    b = open(p, 'rb').read(); n = 0
    for v in (5000000, 4999999): a = struct.pack('<I', v); n += b.count(a); b = b.replace(a, struct.pack('<I', 0 if v == 5000000 else 0))
    assert n == 1, (p, n); f = os.path.join(d, os.path.basename(p)); open(f, 'wb').write(b); return isa.Code(f)
def cells(v, tag):
    b = np.zeros((len(v)//8, 9), 'f4'); b[:, :8] = v.reshape(-1, 8); u = b.reshape(-1, 3).view('u4').astype('u8'); M = 0xffffffff; a, b, c = u.T
    x = a ^ ((b << 7 | b >> 25) & M) ^ ((c << 13 | c >> 19) & M); return np.concatenate([u, (tag << 16 | (x ^ x >> 16) & 0xffff)[:, None]], 1).astype('u4')
def contents(kind, rng):
    l, b = rng.standard_normal(512).astype('f4')*2-3, (rng.standard_normal(512)*.05).astype('f4')
    if kind == 'levels': l = np.round(l*2)/2; b[:] = np.round(b*20)/20
    if kind == 'equal': l[:] = -1; b[:] = .25
    if kind == 'pairs': l[1::2] = l[::2]; b[1::2] = b[::2]
    if kind == 'one list': i = 64*int(rng.integers(8)); l[i:i+64] += 9
    if kind == 'rising': l = np.linspace(-6, 6, 512, dtype='f4'); b[:] = 0
    if kind == 'falling': l = np.linspace(6, -6, 512, dtype='f4'); b[:] = 0
    if kind == 'every 32nd': l[rng.integers(32)::32] += 8
    if kind == 'no numbers': l[rng.integers(0, 512, 60)] = np.nan
    if kind == 'few numbers': l[rng.permutation(512)[:500]] = np.nan
    if kind == 'infinities': l[rng.integers(0, 512, 40)] = np.inf; l[rng.integers(0, 512, 200)] = -np.inf
    if kind == 'minus infinity': b[rng.permutation(512)[:480]] = -np.inf
    if kind == 'negative': b -= 2
    return l.astype('f4'), b
A = dict(x=1, w=2, y0=3, y1=4, y2=5, tx0=6, tx1=7, box=8, status=9, bias=10, ids=11, wt=12, slots=13, gate=14, up=15, down=16); at = {k: (1 << 40)+(v << 20) for k, v in A.items()}
def run(code, me, tag, l, b, u, how, rng):
    mem = {v: rng.integers(1, 255, 8192 if k != 'box' else 16384, dtype='u1') for k, v in at.items()}; bx = np.zeros(16384, 'u1')
    for f in range(3):
        c = cells(l[R[f][0]:R[f][0]+R[f][1]], tag)
        if f != me: c = np.concatenate([c, cells(u[f], tag)])
        if how in ('lost', 'torn', 'old tag') and f == (me+1) % 3:
            i = int(rng.integers(len(c)))
            if how == 'lost': c[i] = 0
            elif how == 'torn': c[i, 1] ^= 1 << int(rng.integers(32))
            else: c[i, 3] = (c[i, 3]-(1 << 16)) & 0xffffffff
        bx[f*BOX:f*BOX+c.size*4] = c.view('u1').ravel()
    mem[at['box']] = bx; mem[at['bias']][:2048] = b.view('u1'); mem[at['status']][:4] = np.array([how == 'failed'], 'u4').view('u1')
    ka = struct.pack('<18Q3If12I', at['x'], *[at['w']]*3, at['y0']+R[me][0]*4, at['y1']+520*me*4, at['y2'], at['tx0'], at['tx1'], *[at[k] for k in ('box', 'status', 'bias', 'ids', 'wt', 'slots', 'gate', 'up', 'down')], 4480, 4480, 8192, 3.998, 0, 0, 0, 4, 8, 4, 100, R[me][1], U[me], me, tag, 0x51385931)
    s = sorted(mem.items()); r = card.launch(code, next(iter(code.kd)), ka, (192, 1, 1), (192, 1, 1), s, threads=1, dry=False)
    return r['us'], s
d = tempfile.mkdtemp(); full = [isa.Code(p) for p in sys.argv[1:3]]; cut = [short(p, d) for p in sys.argv[1:3]]; bad = n = 0
for kind in ('spread', 'levels', 'equal', 'pairs', 'one list', 'every 32nd', 'rising', 'falling', 'no numbers', 'few numbers', 'infinities', 'minus infinity', 'negative', 'failed', 'lost', 'torn', 'old tag'):
    t = [0., 0.]; diff = 0; st = set(); ex = []
    for seed in range(seeds):
        for me in range(3):
            g = np.random.default_rng(1000*seed+me); l, b = contents(kind, g); u = [g.standard_normal(q).astype('f4') for q in U]; tag = int(g.integers(2, 65535)); m = []
            for i in (0, 1): us, s = run((cut if kind in ('lost', 'torn', 'old tag') else full)[i], me, tag, l, b, u, kind, np.random.default_rng(seed)); t[i] += us; m.append(s)
            diff += sum(int((p[1] != q[1]).sum()) for p, q in zip(*m)); n += 1; e = dict(m[1]); st.add(int(e[at['status']][:4].view('u4')[0])); ex = e[at['ids']][:16].view('u4')
    bad += diff > 0; print(f'{kind}: {t[0]/seeds/3:.2f} -> {t[1]/seeds/3:.2f} us, {diff} bytes different, status {sorted(st)}, experts {list(ex)}', flush=True)
print('FAIL' if bad else f'PASS {n} choices')
