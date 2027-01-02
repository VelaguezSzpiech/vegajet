#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_site_sim.py MODULE[,MODULE]   One mixing site (vj_hy41_site4_send64 and builds with the same arguments) of card 0 on the simulated card, the lines of both peers already there:
everything but the link. Outputs against double precision; TL=1: where the time of each group goes, by source part (between barriers)."""
import os, struct, sys, glob, subprocess
sys.path.insert(0, os.environ.get('PLAIN_SIM', '/srv/dev/projects/irongate/sim'))
import numpy as np
import card, isa
M32 = (1 << 32)-1; K = 3072
def mix(h, w): h = ((h ^ w)*0xCC9E2D51) & M32; return h ^ h >> 15
def part(q, *w):
    h = (0x1B873593*(2*q+1)) & M32
    for x in w: h = mix(h, int(x))
    h = (h*0x85EBCA6B) & M32; h ^= h >> 13; h = (h*0xC2B2AE35) & M32; return h ^ h >> 16
def lines(p, tag):
    """The lines a sending group writes: 13 a wave of 64 columns (core/hy41_line.hpp)."""
    v = p.view('<u4').reshape(3, 1024); out = np.zeros((16, 52, 4), '<u4')
    for w in range(16):
        for l in range(52):
            q, n = l & 3, (l >> 2)*3+(l & 3); out[w, l, :3] = v[:, w*64+l]
            if q < 3 and n < 36: out[w, l, 3] = v[n % 3, w*64+52+n//3]
        for ln in range(13):
            c = (tag*0x9E3779B1) & M32
            for q in range(4): c ^= part(q, *out[w, ln*4+q, :3], out[w, ln*4+q, 3] if q < 3 else 0)
            out[w, ln*4+3, 3] = c
    return out
def ref(P, S, post, pn, fn, scale, base, nn):
    P, S, post, pn, fn, scale, base, nn = (np.asarray(a, 'f8') for a in (P, S, post, pn, fn, scale, base, nn)); eps = 1e-6
    y = P.sum(0); z = y/np.sqrt((y*y).mean()+EPS)*pn; x = S+post[:, None]*z; n = 1/np.sqrt((x*x).mean()*1+EPS)
    a = (fn*x[None]).sum((1, 2))*n; sg = lambda q, k: 1/(1+np.exp(-(a[q]*scale[k]+base[q])))
    pre = sg(np.arange(4), 0)+HC; po = sg(np.arange(4, 8), 1)*MAG+HC; c = (pre[:, None]*x).sum(0); return x, c/np.sqrt((c*c).mean()+EPS)*nn, po
def keep(same, name):
    # The memory written by today's kernel, stored once, so that a new build can run alone.
    p = '/srv/dev-bulk/builds/hy41/plain/site_base.npz'
    if name == 'site4_send64.hsaco': np.savez_compressed(p, **{f'm{i}': np.frombuffer(b, 'u1') for i, b in same.items()}); return same
    z = np.load(p); return {i: z[f'm{i}'].tobytes() for i in same}
def const(n):
    t = subprocess.run(['grep', '-rhoE', n+r'\s*=\s*[-0-9.e]+', 'core/hy41_layout.hpp', 'core/hy41_ffn_abi.hpp'], capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__))+'/..').stdout.split('=')[1]; return float(t)
EPS, HC, MAG = const('kRmsEps'), const('kHcEps'), const('kHcMagnitude')
if __name__ == '__main__':
    g = np.random.default_rng(3); f4 = lambda a: np.ascontiguousarray(a).astype('<f4'); tag, stag = 77, 5
    P = f4(g.normal(size=(3, K))); S = f4(g.normal(size=(4, K))*3); post = f4(g.random(4)+.3); pn = f4(g.random(K)+.5); nn = f4(g.random(K)+.5); fn = f4(g.normal(size=(8, 4, K))*.02); scale = f4([.7, .4]); base = f4(g.normal(size=8)*.5)
    X, O, PO = ref(P, S, post, pn, fn, scale, base, nn); at = lambda i: (1 << 40)+(i << 28); pad = lambda a: np.concatenate([a.reshape(-1).copy().view('u1'), np.zeros(-a.nbytes % 4096, 'u1')])
    boxes = [np.zeros(65536, 'u1') for _ in range(4)]                       # to card 1, to card 2, from card 1, from card 2
    for i in (1, 2): b = lines(P[i], tag); boxes[1+i][16384:16384+b.nbytes] = b.reshape(-1).view('u1')
    for mod in sys.argv[1].split(','):
        c = isa.Code(mod); k = next(iter(c.kd)); extra = int(os.environ.get('SYNC', 65536))
        mem = [pad(P[0]), pad(S), pad(pn), pad(post), pad(fn.transpose(0, 2, 1)), pad(scale), pad(base), pad(nn), np.zeros(12288, 'u1'), np.zeros(4096, 'u1'), np.zeros(extra, 'u1')]+[b.copy() for b in boxes]
        a = [at(i) for i in range(len(mem))]
        ka = struct.pack('<6Q', 0, a[11], a[12], 0, a[13], a[14])+struct.pack('<Q2I', a[9], 0, tag)+struct.pack('<9Q4I', a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], 1, 8, 0, 0)+struct.pack('<Q2I', a[10], stag, 0)
        assert len(ka) == 168
        grid = int(os.environ.get('GROUPS', 12)); segs = list(zip(a, mem)); tl = '/srv/dev-bulk/builds/hy41/plain/tl.%d' % os.getpid()
        if os.environ.get('TL'): os.environ['SIM_TL'] = tl; os.environ.setdefault('SIM_TLW', '0')
        f = card.launch(c, k, ka, (grid*256, 1, 1), (256, 1, 1), segs, threads=2, dry=False); fl = lambda i, n: mem[i][:4*n].view('<f4').astype('f8'); rel = lambda o, r: np.linalg.norm(o-r.reshape(-1))/np.linalg.norm(r)
        sent = all((mem[11+i][16384:16384+13312] == lines(P[0], tag).reshape(-1).view('u1')).all() for i in range(2))
        e = [rel(fl(1, 4*K), X), rel(fl(8, K), O), rel(fl(3, 4), PO)]
        same = {i: bytes(mem[i]) for i in (1, 3, 8, 9, 11, 12, 13, 14)}; base0 = keep(same, os.path.basename(mod)); differ = [i for i in same if same[i] != base0[i]]
        print(f'simulator {card.VERSION}  {os.path.basename(mod)} {grid} groups: {f["us"]:.2f} us  relL2 streams {e[0]:.1e} out {e[1]:.1e} post {e[2]:.1e}  status {mem[9][:4].view("<u4")[0]} lines {"equal" if sent else "WRONG"}  {"every byte written equals site4_send64" if not differ else f"DIFFERS from site4_send64 in {differ}"}  {"PASS" if not differ and max(e) < 1e-6 and sent and not mem[9][:4].any() else "FAIL"}', flush=True)
        if os.environ.get('TL'):
            code = {}; import re
            asm = subprocess.run(['/srv/dev/opt/therock-7.12/lib/llvm/bin/llvm-objdump', '-d', '--no-show-raw-insn', mod], capture_output=True, text=True).stdout
            for l in asm.splitlines():
                m = re.search(r'^\s+(\S+.*?)\s*// ([0-9A-F]{12}):', l)
                if m: code[int(m[2], 16)] = m[1]
            fs = sorted(glob.glob(tl+'.*')); os.environ.pop('SIM_TL')
            for p in fs:
                R = [l.split() for l in open(p)]; os.unlink(p)
                open(tl[:-len(str(os.getpid()))]+'last'+os.environ.get('SIM_TLW', '0'), 'a' if p != fs[0] else 'w').writelines(' '.join(r)+'\t'+code.get(int(r[1], 16), '?')+'\n' for r in R)
            print('timeline:', tl[:-len(str(os.getpid()))]+'last'+os.environ.get('SIM_TLW', '0'))
