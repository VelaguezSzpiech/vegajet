#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_ahead_sim.py MODULE [G_ROUTER G_DOWN]...   The five-vector products of core/hy41_ahead.hpp on the simulated card with real weights of layer 14, checked in double precision."""
import mmap, os, struct, sys
SIM = os.environ.get('PLAIN_SIM', '/srv/dev/projects/irongate/sim'); sys.path.insert(0, SIM)
import numpy as np
import card, isa
F = '/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf'
def directory():
    f = open(F, 'rb'); m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); p = 24; nt, nk = struct.unpack_from('<QQ', m, 8)
    def s():
        nonlocal p
        n, = struct.unpack_from('<Q', m, p); v = m[p+8:p+8+n]; p += 8+n; return v.decode('utf8', 'replace')
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}; align = 32
    def val(t):
        nonlocal p
        if t == 8: return s()
        if t == 9:
            e, n = struct.unpack_from('<IQ', m, p); p += 12
            if e == 8:
                for _ in range(n): p += 8+struct.unpack_from('<Q', m, p)[0]
            else: p += n*size[e]
            return None
        v = m[p:p+size[t]]; p += size[t]; return int.from_bytes(v, 'little')
    for _ in range(nk):
        k = s(); t, = struct.unpack_from('<I', m, p); p += 4; v = val(t)
        if k == 'general.alignment': align = v
    out = {}
    for _ in range(nt):
        k = s(); d, = struct.unpack_from('<I', m, p); p += 4; dims = struct.unpack_from(f'<{d}Q', m, p); p += 8*d; t, o = struct.unpack_from('<IQ', m, p); p += 12; out[k] = (dims, t, o)
    base = (p+align-1)//align*align
    return m, base, out
if __name__ == '__main__':
    m, base, T = directory()
    if len(sys.argv) < 3 or sys.argv[2] == 'names':
        print([(k, *v[:2]) for k, v in T.items() if k.startswith('blk.14.')]); sys.exit()
    r = next(v for k, v in T.items() if k == 'blk.14.ffn_gate_inp.weight'); d = next(v for k, v in T.items() if k == os.environ.get('DOWN', 'blk.14.ffn_routed_down.weight'))
    assert r[0] == (3072, 512, 1, 1) and r[1] == 0 and d[0] == (3072, 1536, 1, 1) and d[1] == 8, (r, d)
    R = (np.frombuffer(m, '<u4', 512*3072, base+r[2]) >> 16).astype('<u2').view('u1'); D = np.frombuffer(m, np.uint8, 1536*96*34, base+d[2]).reshape(1536, 96, 34)
    down = np.concatenate([D[:, :, 2:].reshape(1536, 3072), D[:, :, :2].reshape(1536, 192)], 1).reshape(-1).copy()
    g = np.random.default_rng(1); S = (g.normal(size=(4, 3072))*3).astype('f4'); nn = (g.random(3072)+.5).astype('f4'); pn = (g.random(3072)+.5).astype('f4'); y = g.normal(size=3072).astype('f4')
    WR = (R.view('<u2').astype('<u4') << 16).view('<f4').reshape(512, 3072).astype('f8'); WD = (D[:, :, 2:].view('i1').astype('f8')*D[:, :, :2].copy().view('<f2').astype('f8')).reshape(1536, 3072)
    V = np.concatenate([S.astype('f8')*nn, (y.astype('f8')*nn*pn)[None]]); ref = np.concatenate([WR, WD]) @ V.T
    ver = card.VERSION
    for mod in sys.argv[1].split(','):
        c = isa.Code(mod); k = next(iter(c.kd))
        for gr, gd in zip(map(int, sys.argv[2::2]), map(int, sys.argv[3::2])):
            at = lambda i: (1 << 40)+(i << 28); out = np.zeros(2048*8, 'f4')
            seg = lambda w, n, g, first, fmt: struct.pack('<Q4I', w, n, g, first, fmt)
            nr, nd = {(26, 77): (512, 1536), (9, 26): (176, 520), (22, 65): (176, 520), (15, 44): (176, 520)}[gr, gd]      # twenty rows a group: all rows, or one card's third
            ka = struct.pack('<8Q', *[0]*8)+struct.pack('<9Q4I', at(3), at(0), at(2), 0, 0, 0, 0, at(1), 0, 1, 8, 0, 0)+struct.pack('<Q2I', 0, 7, 0)+struct.pack('<4Q', at(4), 0, 0, 0)+seg(at(5), nr, gr, 0, 1)+seg(at(6), nd, gd, 512, 0)
            assert len(ka) == 248
            pad = lambda a: np.concatenate([a.reshape(-1).view('u1'), np.zeros(-a.nbytes % 4096, 'u1')])
            segs = [(at(i), pad(a)) for i, a in enumerate((S, nn, pn, y, out, R, down))]
            f = card.launch(c, k, ka, ((gr+gd)*256, 1, 1), (256, 1, 1), segs, threads=2, dry=False)
            if os.environ.get('WHY'):
                o = segs[4][1].view('f4').reshape(2048, 8)[:, :5]
                for nm, q in (()): print(nm, 'relL2 per vector', [f'{np.linalg.norm(o[q, v]-ref[q, v])/np.linalg.norm(ref[q, v]):.1e}' for v in vs])
                print('rows 0, 1, 512, 513, card and reference', [[o[r].tolist(), ref[r].tolist()] for r in (0, 1, 512, 513)])
                tr = f'/srv/dev-bulk/builds/hy41/plain/why.{os.getpid()}'
                card.launch(c, k, ka, ((gr+gd)*256, 1, 1), (256, 1, 1), segs, threads=2, save=tr); t = card.Stored(tr); os.unlink(tr)
                v = {'base': {}, 'dram': dict(dram=1e6), 'lat_dram=l2': dict(lat_dram=246), 'l1bw': dict(l1=640.), 'ta': dict(ta=1, l1=1e4), 'valu': dict(valu_cost=.1, valu_gap=1), 'gap': dict(valu_gap=4), 'smem': dict(lat_sm=1, lat_sm_miss=1), 'lds': dict(lat_lds=1, lds_gap=1), 'chan': dict(chan=1, l2chan=1), 'l2bw': dict(l2=1e6), 'l2chan': dict(l2chan=1), 'lat_l2': dict(lat_l2=146), 'dram+chan': dict(dram=1e6, chan=1, l2chan=1), 'all_mem': dict(dram=1e6, l2=1e6, l1=1e4, chan=1, l2chan=1, ta=1, lat_dram=246), 'fetch': dict(lat_sm=1, lat_sm_miss=1, branch=1), 'all_alu': dict(valu_cost=.1, valu_gap=1, lat_lds=1, lds_gap=1)}
                print({a: (round(b, 1) if isinstance(b, float) else b) for a, b in f.items()}); print(' '.join(f"{a}:{g['us']:.2f}" for a, g in zip(v, t.play(list(v.values())))), flush=True)
            o = segs[4][1].view('f4').reshape(2048, 8)[:, :5]; m = np.r_[0:nr, 512:512+nd]; vs = [4] if '_q' in mod else [0, 1, 2, 3]; e = (np.linalg.norm((o-ref)[m], axis=0)/np.linalg.norm(ref[m], axis=0))[vs]
            print(f'simulator {ver}  {os.path.basename(mod)} router {gr} + down {gd} groups: {f["us"]:.2f} us  alu {f["alu"]/240*4/(f["us"]*1725)*100:.0f}% of slots  dram {f["dram_b"]/1e6:.2f} MB  at once {f["at_once"]} vgpr {f["vgpr"]}  relL2 {e.max():.1e}  {"PASS" if e.max() < 4e-7 else "FAIL"}', flush=True)
