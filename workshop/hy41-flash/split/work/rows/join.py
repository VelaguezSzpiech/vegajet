#!/usr/bin/env python3
# join.py GU DOWN...   forecast of gate/up and down of one row in ONE launch, from stored traces, no kernel: groups of vj_hy41_gu_s64 first, those of vj_hy41_down_x64
# behind them. A down wave asks for table and weights, then waits for the two gate/up tiles (64 values each) it reads. The poll itself is one uncached load; further
# polls cost nothing here, so this is the favourable side. VGPR and local memory: the larger of the two. Needs an even number of waves a group in both.
import os, sys
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card
D = os.environ['TMPDIR'] + '/tr'; ROW, SYNC = 1 << 31, 1 << 30
SALU, VALU, LDS, LOAD, STORE, ATOMIC, SMEM, WAIT, BRANCH, BARRIER, END = range(11)
class T:
    def __init__(s, f):
        b = open(f, 'rb').read(); s.f = f; s.h = np.frombuffer(b, np.uint64, 8).astype(int).tolist(); z, n = s.h[1], s.h[2]
        s.ops = [card.Op.from_buffer_copy(b[64+z*i:64+z*i+z]) for i in range(n)]; p = 64+z*n; s.g = []
        for g in range(s.h[6]):
            ws = []
            for w in range(s.h[3]):
                e, l = np.frombuffer(b, np.uint64, 2, p).astype(int); p += 16; ev = np.frombuffer(b, np.uint32, 3*e, p).reshape(e, 3); p += 12*e; ln = np.frombuffer(b, np.uint64, l, p); p += 8*l
                out = []
                for o, a, m in ev.tolist():
                    if m & ROW: out += [(o+i, 0, 0) for i in range(m & ~ROW)]
                    else: out.append((o, a, m))
                ws.append((out, ln.tolist()))
            s.g.append(ws)
def write(f, h, ops, groups):
    with open(f, 'wb') as o:
        h = list(h); h[2] = len(ops); h[6] = len(groups); o.write(np.array(h, np.uint64).tobytes()); o.write(b''.join(bytes(x) for x in ops))
        for ws in groups:
            for ev, ln in ws: o.write(np.array([len(ev), len(ln)], np.uint64).tobytes()); o.write(np.array(ev, np.uint32).reshape(-1, 3).tobytes()); o.write(np.array(ln, np.uint64).tobytes())
def play(f, par={}): return card.Stored(f).play([par])[0]
def join(gu, dn, order='mixed', wait=True, vgpr=None):
    no = len(gu.ops); ops = list(gu.ops); top = max(o.pc for o in gu.ops)//256*256+512
    for o in dn.ops: q = card.Op.from_buffer_copy(bytes(o)); q.pc += top; ops.append(q)
    w0 = next(i for i, o in enumerate(ops) if o.unit == WAIT and o.vm == 0); at = next(i for i, o in enumerate(ops) if o.unit == ATOMIC)
    lo = card.Op.from_buffer_copy(bytes(next(o for o in dn.ops if o.unit == LOAD and o.nbytes == 4))); lo.glc = 1; lo.pc = ops[no].pc; ops.append(lo); poll = len(ops)-1
    U = lambda e: ops[e[0]].unit; A, G = {}, []
    for i, ws in enumerate(gu.g):
        ev, ln = ws[0]; slot, g16 = i & 15, i >> 4; raw, ch = g16//6, g16 % 6; tg = (raw+slot+ch) & 7
        st = [k for k, e in enumerate(ev) if U(e) == STORE and (e[2] & ~SYNC) > 1]
        if len(st) > 1:                                                   # this group ended the tile and wrote 64 activations
            e = ev[st[-1]]; A[slot, tg] = ln[e[1]+1:e[1]+1+(e[2] & ~SYNC)]; key = (1 << 50) + slot*8+(tg >> 1)
            ln = ln+[4, key >> 6, key]; ev = ev[:st[-1]+1]+[(w0, 0, 0), (at, len(ln)-3, 1 | SYNC)]+ev[st[-1]+1:]; ws = [(ev, ln), ws[1]]
        G.append(ws)
    assert len(A) == 128, len(A)
    S, H = 1 << 38, []
    for i, ws in enumerate(dn.g):
        nw = []; place, blk = i & 15, i >> 4 & 1
        for w, (ev, ln) in enumerate(ws):
            ln = list(ln); ev = [(o+no, a, m) for o, a, m in ev]; tg = blk*4+w*2
            for o, a, m in ev:
                u, n = ops[o].unit, m & ~SYNC
                if u == SMEM: ln[a:a+n] = [x+S for x in ln[a:a+n]]
                elif u in (LOAD, STORE, ATOMIC): 
                    ln[a+1:a+1+n] = [x+S for x in ln[a+1:a+1+n]]
                    if m & SYNC: ln[a+1+n] += S << 6
            first = next(k for k, e in enumerate(ev) if U(e) == WAIT and any(U(x) == LOAD and ops[x[0]].nbytes == 4 for x in ev[:k]))
            rd = [k for k in range(first) if U(ev[k]) == LOAD and ops[ev[k][0]].nbytes == 8]; assert len(rd) == 1, (i, w, rd, [(ops[e[0]].nbytes, e[2]) for e in ev[:first] if U(e) == LOAD])
            o, a, m = ev[rd[0]]; new = A[place, tg]+A[place, tg+1]; at_in = len(ln); ln += [ln[a]]+new; key = (1 << 50) + place*8+(tg >> 1); at_p = len(ln); ln += [4, key >> 6, key, 2]
            ev = ev[:rd[0]]+ev[rd[0]+1:first]+([(poll, at_p, 1 | SYNC), (w0, 0, 0)] if wait else [])+[(o, at_in, len(new))]+ev[first:]; nw.append((ev, ln))
        H.append(nw)
    if order == 'expert': G = [G[i] for i in sorted(range(768), key=lambda i: (i & 15, i))]; H = [H[i] for i in sorted(range(768), key=lambda i: (i & 15, i))]
    h = list(gu.h); h[4], h[5] = vgpr or max(gu.h[4], dn.h[4]), max(gu.h[5], dn.h[5]); return h, ops, G+H
if __name__ == '__main__':
    P = lambda n: next(D+'/'+n+'/'+f for f in sorted(os.listdir(D+'/'+n)) if ('gu_s64' in f and 'rows' not in f if n[0] == 'o' else 'x64' in f))
    import glob
    g = sys.argv[1]; gu = T(P('one'+g)); a = play(gu.f)['us']
    for d in sys.argv[2:]:
        dn = T(P('j'+d)); old = play(glob.glob(D+f'/j{d}/0000*')[0])['us']; x = play(dn.f)['us']; print(f'gu {g} down {d}: waves {gu.h[3:6]} {dn.h[3:6]}  separate today {a:.2f} + {old:.2f} = {a+old:.2f}; with x64 {a:.2f} + {x:.2f} = {a+x:.2f}', flush=True)
        for n, kw in [('joined', {}), ('joined, by expert', dict(order='expert')), ('joined, without waiting', dict(wait=False)), ('joined, 40 registers', dict(vgpr=40))]:
            f = os.environ['TMPDIR']+f'/join-{g}.trc'; write(f, *join(gu, dn, **kw)); r = play(f); print(f'   {n:26}{r["us"]:7.2f}  {r["us"]-a-old:+.2f} against today  {r["us"]-a-x:+.2f} against x64  waves a SIMD {r["waves_simd"]:.0f}', flush=True)
