#!/usr/bin/env python3
# count.py TRACE MODULE KERNEL WEIGHTS PRODUCTS   executed instructions per 64 weights, by kind. WEIGHTS: distinct weights decoded once, PRODUCTS: weights x rows
import sys, collections, functools
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
tr, mod, name, W, Q = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
code = isa.Code(mod) if hasattr(isa, 'Code') else isa.load(mod)
at = {i.pc: i for i in code.ins}
d = np.memmap(tr, np.uint8); a = np.frombuffer(d[:64], np.uint64).astype(int)
ops = (card.Op*a[2]).from_buffer_copy(d[64:64+a[1]*a[2]].tobytes()); p = 64+a[1]*a[2]; n = np.zeros(a[2]+1); lc = collections.defaultdict(list)
for w in range(a[6]*a[3]):
    ne, nl = np.frombuffer(d[p:p+16], np.uint64).astype(int); ev = np.frombuffer(d[p+16:p+16+12*ne], np.uint32).reshape(-1, 3); p += 16+12*ne+8*nl
    row = ev[:, 2] >> 31 == 1; np.add.at(n, ev[~row, 0], 1)
    for o_, at_, _ in ev[~row] if w % 9 == 0 else ():
        if ops[o_].unit == 2: lc[o_].append(at_/10)
    s = ev[row, 0]; c = ev[row, 2] & 0x7fffffff; e = np.zeros(a[2]+1); np.add.at(e, s, 1); np.add.at(e, s+c, -1); n += np.cumsum(e)
def kind(o, i):
    b = i.base
    if o.unit == 1:
        if 'dot2' in b or 'fma_mix' in b: return 'V product'
        if 'readlane' in b or 'readfirstlane' in b: return 'V lane to scalar'
        if 'bfi' in b or 'bcnt' in b: return 'V signs'
        if 'lsh' in b or 'and' in b or '_or' in b or 'bfe' in b: return 'V shifts/index/mask'
        if 'fma' in b or 'mul' in b or 'add_f' in b or 'cvt' in b or 'mac' in b or 'max_f' in b or 'min_f' in b: return 'V scale and sums'
        return 'V moves and rest'
    return {0: 'S arithmetic', 2: 'local memory', 3: 'load', 4: 'store', 5: 'atomic', 6: 'scalar load', 7: 'wait', 8: 'branch', 9: 'barrier'}.get(o.unit, 'other')
h = collections.Counter(); v = 0; sub = collections.Counter()
for k, o in enumerate(ops):
    if n[k] and o.pc in at: c = kind(o, at[o.pc]); h[c] += n[k]; v += n[k]*(o.unit == 1); sub[c, at[o.pc].base] += n[k]
print(name, 'executed per 64 distinct weights / per 64 products;  vector us at full use = n x 4.24 cycles / 240 SIMD / 1725')
for c, x in sorted(h.items(), key=lambda z: (z[0][:2], -z[1])): print(f'  {c:22}{x/W*64:7.3f}{x/Q*64:8.3f}   {x*4.24/240/1725 if c[0] == "V" else 0:6.2f} us  ', ', '.join(f'{b} {y/W*64:.2f}' for (q, b), y in sub.most_common() if q == c)[:150])
print(f'  all vector            {v/W*64:7.3f}{v/Q*64:8.3f}   {v*4.24/240/1725:6.2f} us')
tot = ideal = 0
for o_, x in sorted(lc.items()):
    b = at[ops[o_].pc].base
    if 'read' not in b or n[o_] < 1000: continue
    lo = min(x); tot += n[o_]*np.mean(x); ideal += n[o_]*lo; sub['L', b] += 1
    if sub['L', b] <= 3: print(f'  {b:22} cycles of local memory a run: mean {np.mean(x):5.2f}, least {lo:5.2f}, most {max(x):5.2f}')
print(f'  local reads: {tot/60/1725:.2f} us of each unit, without conflicts {ideal/60/1725:.2f} us, a group {tot/a[6]:.0f} and {ideal/a[6]:.0f} cycles')
print('  slow multiplications executed:', {b: int(y) for (q, b), y in sub.items() if b in ('v_mul_lo_u32','v_mul_hi_u32','v_mul_hi_i32','v_mad_u64_u32')})
