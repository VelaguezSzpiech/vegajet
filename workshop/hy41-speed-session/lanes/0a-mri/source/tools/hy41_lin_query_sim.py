#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_lin_query_sim.py OLD NEW [CASE...]   vj_hy41_lin_beside against vj_hy41_lin_query: every buffer bit by bit, forecast.
CASE nh,sparse,pos[,sub[,odd]]: sub 0 as the engine chooses; odd 1: sinks, query and cache with zeros, FP16 subnormals and large values."""
import os, struct, sys
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
S = lambda i: 0x100000000000+i*0x10000000000
rng = np.random.default_rng(5)
f32 = lambda n, s=1.: (rng.standard_normal(n)*s).astype(np.float32).view(np.uint8).copy()
def q8s(n):
    w = rng.integers(0, 256, n*4352, dtype=np.uint8); r = w.reshape(-1, 4352)
    r[:, :256] = (rng.random((n, 128))*.01+1e-3).astype(np.float16).view(np.uint8); return w
def main():
    old, new, bad, n_ = isa.Code(sys.argv[1]), isa.Code(sys.argv[2]), 0, 0
    print('simulator', card.version(), flush=True)
    for case in sys.argv[3:] or ['22,0,200', '22,0,1500', '11,1,200', '11,1,60000']:
        nh, sparse, pos, sub, odd = (list(map(int, case.split(',')))+[0, 0])[:5]
        first = pos+1-1024 if not sparse and pos >= 1024 else 0
        sel = sparse and pos >= 2048
        n = 2048-4+1+pos % 4 if sel else pos+1-first
        blocks, chunks = (n+15)//16, (nh+3)//4
        if not sub:
            sub = 1
            while sub < 4 and (blocks+sub-1)//sub*chunks > 100: sub *= 2
        while (blocks+sub-1)//sub > 32: sub *= 2
        rows = (blocks+sub-1)//sub; core = rows*chunks; tiles = nh*4; store = int(sparse)
        cells = 1024 if not sparse else (pos//4+1)*4 if sel else (n+3)//4*4
        cache = (rng.standard_normal(cells*576)*.7).astype(np.float16)
        ids = np.sort(rng.choice(max(pos//4, 512), 512, False)).astype(np.uint32); ids[-1] = pos//4
        seg = dict(qh=f32(nh*1600, .12), cache=cache.view(np.uint8).copy(), sinks=f32(nh), lat=np.zeros(nh*2048, np.uint8), sel=ids.view(np.uint8).copy(), tmp=np.zeros(32*32*516*4, np.uint8),
                   done=np.zeros(64, np.uint8), gw=q8s(tiles*48), x=f32(3072), gy=np.zeros(tiles*256, np.uint8), ik=f32(128), k_norm=f32(128), tr=f32(2*128*128, .1), ape=f32(512), c_norm=f32(128),
                   pool_rope=f32(64), raw=(rng.standard_normal(4096*256)*.5).astype(np.float16).view(np.uint8).copy(), keys=np.zeros((pos//4+4096)*512, np.uint8), screen=np.zeros((pos//4+4096)*256, np.uint8))
        if odd:
            c = seg['cache'].view(np.uint16); k = rng.integers(0, len(c), len(c)//4); c[k] = rng.choice(np.array([0, 0x8000, 1, 0x8001, 0x03ff, 0x7bff, 0xfbff], np.uint16), len(k))
            q = seg['qh'].view(np.float32); k = rng.integers(0, len(q), len(q)//4); q[k] = rng.choice(np.array([0., -0., 1e-40, -1e-40, 1e-3, 3.], np.float32), len(k))
            seg['sinks'].view(np.float32)[::3] = -200.; seg['sinks'].view(np.float32)[1::3] = 200.
        at = {k: S(i+1) for i, k in enumerate(seg)}
        b = struct.pack('<7Q10I3Q2I9Q2I', at['qh'], at['cache'], at['sinks'], at['lat'], at['sel'] if sel else 0, at['tmp'], at['done'], nh, sparse, first, n, blocks, sub, rows, chunks, core, store,
                        at['gw'], at['x'], at['gy'], tiles, 0, *[at[k] if store else 0 for k in ('ik', 'k_norm', 'tr', 'ape', 'c_norm', 'pool_rope', 'raw', 'keys', 'screen')], pos, 0)
        assert len(b) == 208
        res = []
        for c, name in ((old, 'vj_hy41_lin_beside'), (new, 'vj_hy41_lin_query')):
            m = {k: v.copy() for k, v in seg.items()}
            res.append((card.launch(c, name, b, ((core+store+tiles)*256, 1, 1), (256, 1, 1), [(at[k], v) for k, v in m.items()], threads=1, dry=False)['us'], m))
        (a, o), (z, g) = res
        diff = [k for k in seg if not (o[k] == g[k]).all()]
        ok = not diff and o['lat'].any() and np.isfinite(o['lat'].view(np.float32)).all() and not g['done'].any() and (not store or (o['raw'] != seg['raw']).any()); bad += not ok; n_ += 1
        print(f'nh {nh} sparse {sparse} pos {pos:6d} sub {sub} rows {rows:2d} odd {odd}: {a:.2f} -> {z:.2f} us; bits {"PASS" if ok else "FAIL "+str(diff)}', flush=True)
    print(f'{n_-bad} of {n_} cases PASS'); sys.exit(bad != 0)
main()
