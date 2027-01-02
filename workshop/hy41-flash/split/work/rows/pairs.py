#!/usr/bin/env python3
# pairs.py LAYER A B   two neighbouring launches of today's step (pairs/dump.txt, live modules split9/modk) as ONE launch, forecast from their traces, no kernel.
# Same addresses in both, so the waits follow from who writes what the second one reads: a wave of B polls in front of such a read until all writers have ended.
# as is: poll where the read stands today; late: the read moved behind the loads in front of its first s_waitcnt; free: no wait at all (bound, wrong values).
# Smaller groups are filled up with empty waves. Polls after the first cost nothing here. Card memory as in the dump, zero.
import os, re, struct, sys
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
from glob import glob
P = '/srv/dev-bulk/builds/hy41/split9/pairs/'; MOD = '/srv/dev-bulk/builds/hy41/split9/modk'
ROW, SYNC = 1 << 31, 1 << 30; SALU, VALU, LDS, LOAD, STORE, ATOMIC, SMEM, WAIT, BRANCH, BARRIER, END = range(11)
fn = {}
def code(k):
    if k not in fn:
        for f in sorted(glob(MOD+'/*.hsaco')):
            if (k+'.kd').encode() in open(f, 'rb').read(): fn[k] = isa.Code(f); break
    return fn[k]
mem, runs = [], []
for s in open(P+'dump.txt'):
    p = s.split()
    if p[1] != '0': continue
    if p[0] == 'MEM': mem.append((int(p[2]), int(p[3])))
    else: runs.append((int(p[2]), p[3], p[4], int(p[5]), int(p[6]), int(p[7]), bytes.fromhex(p[8])))
mem.sort(); st = np.array([m[0] for m in mem], np.uint64)
def owner(v):
    i = int(np.searchsorted(st, v, 'right'))-1; return mem[i] if i >= 0 and v < mem[i][0]+mem[i][1] else None
def trace(l, k, tag):
    _, k, what, gx, gy, b, ka = next(r for r in runs if r[0] == l and r[1].startswith('vj_hy41_'+k)); own = sorted({owner(v) for v in struct.unpack(f'<{len(ka)//8}Q', ka[:len(ka)//8*8])}-{None})
    s = [(a, np.zeros((n+4095) & ~4095, 'u1')) for a, n in own]
    s += [(v, np.zeros(1 << 20, 'u1')) for v in sorted({v & ~4095 for v in struct.unpack(f'<{len(ka)//8}Q', ka[:len(ka)//8*8]) if 1 << 40 <= v < 4 << 40 and not owner(v)})]      # boxes on the other cards
    if 'down' in k: ids = struct.unpack_from('<Q', ka, 8)[0]; o, z = owner(ids); next(v for a, v in s if a == o)[ids-o:ids-o+64] = np.arange(3, 3+16*29, 29, dtype='<u4').view('u1')
    f = P+f'{l}-{tag}.trc'; r = card.launch(code(k), k, ka, (gx*b, gy, 1), (b, 1, 1), s, threads=1, save=f); return f, r, what, gx
class T:
    def __init__(s, f):
        b = open(f, 'rb').read(); s.h = np.frombuffer(b, np.uint64, 8).astype(int).tolist(); z, n = s.h[1], s.h[2]; s.ops = [card.Op.from_buffer_copy(b[64+z*i:64+z*i+z]) for i in range(n)]; p = 64+z*n; s.g = []
        for g in range(s.h[6]):
            ws = []
            for w in range(s.h[3]):
                e, l = np.frombuffer(b, np.uint64, 2, p).astype(int); p += 16; ev = np.frombuffer(b, np.uint32, 3*e, p).reshape(e, 3); p += 12*e; ln = np.frombuffer(b, np.uint64, l, p); p += 8*l; out = []
                for o, a, m in ev.tolist(): out += [(o+i, 0, 0) for i in range(m & ~ROW)] if m & ROW else [(o, a, m)]
                ws.append((out, ln.tolist()))
            s.g.append(ws)
def write(f, h, ops, groups):
    with open(f, 'wb') as o:
        h = list(h); h[2] = len(ops); h[6] = len(groups); o.write(np.array(h, np.uint64).tobytes()); o.write(b''.join(bytes(x) for x in ops))
        for ws in groups:
            for ev, ln in ws: o.write(np.array([len(ev), len(ln)], np.uint64).tobytes()); o.write(np.array(ev, np.uint32).reshape(-1, 3).tobytes()); o.write(np.array(ln, np.uint64).tobytes())
def lines(ops, ev, ln):
    o, a, m = ev; u, n = ops[o].unit, m & ~SYNC; return ln[a:a+n] if u == SMEM else ln[a+1:a+1+n]
def join(A, B, mode, vgpr=None):
    no = len(A.ops); ops = list(A.ops); top = max(o.pc for o in A.ops)//256*256+512; C0 = 0x500000000000 >> 6; S = 1 << 38
    for o in B.ops: q = card.Op.from_buffer_copy(bytes(o)); q.pc += top; ops.append(q)
    src = next(o for t in (A, B) for o in t.ops if o.unit == LOAD); lo = card.Op.from_buffer_copy(bytes(src)); lo.glc = 1; lo.nbytes = 4; lo.pc = ops[no].pc; poll = len(ops); ops.append(lo)
    sto = card.Op.from_buffer_copy(bytes(next(o for t in (A, B) for o in t.ops if o.unit == STORE))); done = len(ops); ops.append(sto); wt = next(i for i, o in enumerate(ops) if o.unit == WAIT and o.vm == 0)
    who = {}
    for i, ws in enumerate(A.g):
        for ev, ln in ws:
            for e in ev:
                if A.ops[e[0]].unit in (STORE, ATOMIC):
                    for x in lines(A.ops, e, ln): who.setdefault(x, set()).add(i)
    keys, H, nb = {}, [], 0
    for ws in B.g:
        nw = []
        for ev, ln in ws:
            ln = list(ln); out = []; seen = set(); parked = []
            for o, a, m in ev:
                u = B.ops[o].unit; n = m & ~SYNC; ps = frozenset()
                if u in (LOAD, SMEM): ps = frozenset().union(*[who.get(x, ()) for x in lines(B.ops, (o, a, m), ln)] or [()])
                if u == SMEM: ln[a:a+n] = [x+S if x >= C0 else x for x in ln[a:a+n]]
                elif u in (LOAD, STORE, ATOMIC): ln[a+1:a+1+n] = [x+S if x >= C0 else x for x in ln[a+1:a+1+n]]
                e = (o+no, a, m); new = ps-seen
                if mode == 'free' or not ps: 
                    if u == WAIT and parked:
                        for q in parked: out += q
                        parked = []
                    out.append(e); continue
                pre = []
                if new:
                    key = keys.setdefault(frozenset(ps), (1 << 50)+len(keys)*64); at = len(ln); ln += [4, key >> 6, key, len(ps)]; pre = [(poll, at, 1 | SYNC), (wt, 0, 0)]; seen |= ps; nb += 1
                if mode == 'late' and u == LOAD: parked.append(pre+[e])
                else: out += pre+[e]
            for q in parked: out += q
            nw.append((out, ln))
        H.append(nw)
    G = []
    for i, ws in enumerate(A.g):
        mine = [k for ps, k in keys.items() if i in ps]; ws = [(list(ev), list(ln)) for ev, ln in ws]
        if mine:
            w = max((j for j, (ev, ln) in enumerate(ws) if any(A.ops[e[0]].unit in (STORE, ATOMIC) for e in ev)), default=0); ev, ln = ws[w]
            cut = len(ev)-(1 if ev and A.ops[ev[-1][0]].unit == END else 0); add = [(wt, 0, 0)]
            for k in mine: add.append((done, len(ln), 1 | SYNC)); ln += [4, k >> 6, k]
            ws[w] = (ev[:cut]+add+ev[cut:], ln)
        G.append(ws)
    W = max(A.h[3], B.h[3]); pad = lambda g: [ws+[([], [])]*(W-len(ws)) for ws in g]
    h = list(A.h); h[3], h[4], h[5] = W, vgpr or max(A.h[4], B.h[4]), max(A.h[5], B.h[5]); return (h, ops, pad(G)+pad(H)), len(keys), nb
def play(f): return card.Stored(f).play([{}])[0]
if __name__ == '__main__':
    l, a, b = int(sys.argv[1]), sys.argv[2], sys.argv[3]; fa, ra, wa, ga = trace(l, a, 'a'); fb, rb, wb, gb = trace(l, b, 'b'); A, B = T(fa), T(fb); s = ra['us']+rb['us']
    fit = lambda h: min(10, 256//h[4])*4//h[3] if not h[5] else min(min(10, 256//h[4])*4//h[3], 65536//h[5])
    print(f'layer {l} {a} + {b}: {ra["us"]:.2f} + {rb["us"]:.2f} = {s:.2f} us; card memory {ra["dram_b"]/966e3:.1f} + {rb["dram_b"]/966e3:.1f} us; groups {ga} + {gb}, waves {A.h[3]} / {B.h[3]}, registers {A.h[4]} / {B.h[4]}, local {A.h[5]} / {B.h[5]}, fit on the card alone {60*fit(A.h)} / {60*fit(B.h)}', flush=True)
    for m in ('as is', 'late', 'free'):
        (h, ops, g), k, nb = join(A, B, m); write(P+f'{l}-j.trc', h, ops, g); r = play(P+f'{l}-j.trc'); print(f'   {m:6} {r["us"]:6.2f} us  {r["us"]-s:+.2f}   fit {60*fit(h)} of {len(g)} groups, {k} counters, {nb} waits', flush=True)
