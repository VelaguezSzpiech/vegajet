#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_core_val_sim.py OLD_LIN OLD_ATTN NEW [CASE...]   vj_hy41_lin_beside + vj_hy41_q8s_val against vj_hy41_core_val: same bits, forecast.
CASE nh,sparse,pos (default: a window and a sparse layer at short and long context). One simulator thread: waiting groups are repeatable."""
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
    lin, attn, new = (isa.Code(x) for x in sys.argv[1:4]); bad = 0
    print('simulator', card.version(), flush=True)
    for case in sys.argv[4:] or ['22,0,200', '22,0,1500', '11,1,200', '11,1,60000']:
        nh, sparse, pos = map(int, case.split(','))
        first = pos+1-1024 if not sparse and pos >= 1024 else 0
        sel = sparse and pos >= 2048
        n = 2048-4+1+pos % 4 if sel else pos+1-first
        blocks, chunks = (n+15)//16, (nh+3)//4
        sub = 1
        while sub < 4 and (blocks+sub-1)//sub*chunks > 100: sub *= 2
        while (blocks+sub-1)//sub > 32: sub *= 2
        rows = (blocks+sub-1)//sub; core = rows*chunks; tiles = nh*4
        cells = (max(n, 1024) if not sparse else (pos//4+1)*4 if sel else (n+3)//4*4)
        cache = (rng.standard_normal(cells*576)*.7).astype(np.float16).view(np.uint8).copy()
        ids = np.sort(rng.choice(max(pos//4, 512), 512, False)).astype(np.uint32); ids[-1] = pos//4
        seg = dict(qh=f32(nh*1600, .12), cache=cache, sinks=f32(nh), lat=np.zeros(nh*2048, np.uint8), sel=ids.view(np.uint8).copy(), tmp=np.zeros(32*32*516*4, np.uint8),
                   done=np.zeros(64, np.uint8), gw=q8s(tiles*48), x=f32(3072), gy=np.zeros(tiles*256, np.uint8), vb=q8s(tiles*8), o=np.zeros(tiles*256, np.uint8), ready=np.zeros(64, np.uint8))
        at = {k: S(i+1) for i, k in enumerate(seg)}
        b = struct.pack('<7Q10I3Q2I9Q2I', at['qh'], at['cache'], at['sinks'], at['lat'], at['sel'] if sel else 0, at['tmp'], at['done'], nh, sparse, first, n, blocks, sub, rows, chunks, core, 0,
                        at['gw'], at['x'], at['gy'], tiles, 0, *[0]*9, pos, 0)
        assert len(b) == 208
        def run(todo):
            m = {k: v.copy() for k, v in seg.items()}; us = []
            for c, name, ka, g, again in todo:
                for _ in range(again): f = card.launch(c, name, ka, (g*256, 1, 1), (256, 1, 1), [(at[k], v) for k, v in m.items()], threads=1, dry=False)
                us.append(f['us'])
            return m, us
        old, a = run([(lin, 'vj_hy41_lin_beside', b, core+tiles, 1), (attn, 'vj_hy41_q8s_val', struct.pack('<4Q2I', at['lat'], at['vb'], at['gy'], at['o'], nh, 0), tiles, 1)])
        if 'vj_hy41_core_val' not in new.kd:          # another build of the same core kernel
            got, c = run([(new, 'vj_hy41_lin_beside', b, core+tiles, 2)])
            ok = all((old[k] == got[k]).all() for k in ('lat', 'gy')) and not got['done'].any() and old['lat'].any() and np.isfinite(old['lat'].view(np.float32)).all(); bad += not ok
            print(f'nh {nh} sparse {sparse} pos {pos:6d} rows {rows}: {a[0]:.2f} -> {c[0]:.2f} us; bits {"PASS" if ok else "FAIL"}', flush=True); continue
        got, c = run([(new, 'vj_hy41_core_val', b+struct.pack('<3Q', at['vb'], at['o'], at['ready']), core+tiles, 2)])    # twice: the word is clear again
        ok = all((old[k] == got[k]).all() for k in ('o', 'lat')) and not got['ready'].any() and not got['done'].any() and old['o'].any() and np.isfinite(old['o'].view(np.float32)).all()
        bad += not ok
        print(f'nh {nh} sparse {sparse} pos {pos:6d} groups {core}+{tiles}: core {a[0]:.2f} + values {a[1]:.2f} = {sum(a):.2f} us, together {c[0]:.2f} us, saves {sum(a)-c[0]:.2f} us + one launch; bits {"PASS" if ok else "FAIL"}', flush=True)
    sys.exit(bad != 0)
main()
