"""CPU arithmetic/index oracle, no model files. python3 -B test_paired.py"""
from ctypes import CDLL, c_float
from random import Random
from struct import pack, unpack
from pathlib import Path
import re
r = Random(107)
fma=CDLL('libm.so.6').fmaf
fma.restype=c_float
fma.argtypes=[c_float]*3
f=lambda x:c_float(x).value
bits=lambda x:pack('<f',x)
h=lambda x:unpack('<e',pack('<e',x))[0]
# Four-lane reductions and final destination address, including masked K tails.
for cols in (42,43):
    seen=set()
    for tile in range(3):
        for tid in range(1024):
            wave,lane=divmod(tid,64)
            row=tile*256+(tid>>2)
            s=tid%4
            ks=[s+4*i for i in range(11) if s+4*i<cols]
            assert ks==list(range(s,cols,4))
            assert (row*cols+ks[-1]+1)*16<=768*cols*16 and 2*ks[-1]+1<88
            if lane%4==0:
                dst=tile*256+wave*16+lane//4
                assert dst==row and dst not in seen
                seen.add(dst)
    assert seen==set(range(768))
for m in range(9,31):
    for n in range(10*((m+7)//8) if m>17 else 10*((m+3)//4),10*m+1):
        valid=[divmod(b-m,3) for b in range(m,m+30*m) if (b-m)//3<n]
        assert valid==[(i,t) for i in range(n) for t in range(3)]
# Synthetic E2M1x2 x Q8, independently calculated integer dots then compare
# stripped v011 K sequence to uniform 11 trips. Includes all nt specializations.
tab=[-24,-12,-8,-6,-2,0,4,16]
def decode(n):return tab[n&7]+(n&8)
def dp(w,x):
    prod=0
    for j in range(4):
        for side in range(2):
            for i in range(4):
                prod+=decode(w[4*j+i]>>(4*side))*x[8*j+4*side+i]
    return prod>>1
count=0
for cols in (42,43):
    for nt in range(1,9):
        T=nt if nt<=2 else (nt+1)&~1
        cap=nt if nt<=2 else 4 if nt<=4 else 8
        assert nt<=T<=cap
        for trial in range(8):
            W=[r.randbytes(16) for _ in range(cols)]
            D=[2.**r.randrange(-12,10) for _ in W]
            for t in range(T):
                if t>=nt:continue
                X=[[r.randrange(-128,128) for _ in range(32)] for _ in W]
                S=[f(r.random()) for _ in W]
                P=[sum(decode(w[i]>>shift)//2*x[i//4*8+shift+i%4] for i in range(16) for shift in (0,4)) for w,x in zip(W,X)]
                Q=[dp(w,x) for w,x in zip(W,X)]
                assert P==Q
                a=[0.]*4;b=[0.]*4
                for lane in range(4):
                    n=(cols+3-lane)//4
                    for j in range(0,n,2):
                        for k in range(j,min(j+2,n)):
                            z=lane+4*k
                            a[lane]=fma(P[z],f(D[z]*S[z]),a[lane])
                for i in range(11):
                    for l in range(4):
                        k=4*i+l
                        if k<cols:b[l]=fma(Q[k],f(D[k]*S[k]),b[l])
                for mask in (1,2):b=[f(b[i]+b[i^mask]) for i in range(4)]
                assert bits(f(f(a[0]+a[1])+f(a[2]+a[3])))==bits(b[0]);count+=1
# In-band 64-bit cells, rank-order sum, deliberate order/precision faults.
def ordered(x):return f(f(f(0.+x[0])+x[1])+x[2])
for tag in (1,32768,65535):
    vals=[[65504.,1.,-1.],[-65504.,2**-12,2**-15],[2**-20,2**-13,1.]]
    cells=[pack('<eeeH',*v,tag) for v in vals]
    for me in range(3):
        ranks=[unpack('<eeeH',c) for c in cells]
        assert all(v[3]==tag for v in ranks)
        for e in range(3):
            xs=[h(vals[k][e]) if k==me else ranks[k][e] for k in range(3)]
            assert bits(ordered(xs))==bits(ordered([h(v[e]) for v in vals]))
assert ordered([65504.,-65504.,2**-20])!=ordered([65504.,2**-20,-65504.])
assert ordered([1.,2**-12,2**-13])!=h(ordered([1.,2**-12,2**-13]))
isa=Path('pairrows.isa').read_text()
assert isa.count('buffer_wbinvl1_vol')>=2 and isa.count('s_barrier ')==4
assert not re.search(r'v_mul_(lo|hi)_[iu]32|s_bfe_i64',isa)
assert 'PASS' in Path('pairrows.gate').read_text() and '32   28' in Path('pairrows.gate').read_text()
s=Path('pairrows.hip').read_text()
ref=Path('rowdown.hip').read_text()
assert ref[ref.index('static_assert'):ref.index('__device__ static __forceinline__ void compact_rows')] in s
assert '    __builtin_assume(k->mix.nreads==1 && k->mix.u2==nullptr);' in s
host=Path('../phase.cpp').read_text()
assert 'mix_args(s, &b.attn_write, s.u, nullptr, {read_of(b.ffn_read, b.ffn_norm, s.h2)})' in host
assert 'if (down_chunks() != 1)' in host
orig=Path('../../ten100.xSt4H2/follow/down/paired.hip').read_text()
assert orig[orig.index('struct Acts'):orig.index('    if (blockIdx.x < ka->m)')] in s
assert orig[orig.index('    const auto& arg ='):]==s[s.index('    const auto& arg ='):]
print("PASS: grid M9..30; 42/43 K; nt 1..8;",count,"synthetic fp32 outputs; row fetch same, negative controls and ISA")
