"""CPU oracle for mxfp4dot.hip; no model/request data, no GPU. python3 -B test_cpu.py"""
from ctypes import CDLL, c_float
from random import Random
from struct import pack
from pathlib import Path
r=Random(1175)
fma=CDLL('libm.so.6').fmaf; fma.restype=c_float; fma.argtypes=[c_float]*3
f=lambda x:c_float(x).value
bits=lambda x:pack('<f',x)
def s8(x): x&=255; return x-256 if x>=128 else x
def perm8(s0,s1,sel):
    src=(s0<<32)|s1; out=0
    for i in range(4): out|=((src>>(8*((sel>>(8*i))&7)))&255)<<(8*i)
    return out
def twice(n): return ((perm8(0x9084807e,0x7a787468,n&0x07070707)+(n&0x08080808))&0xffffffff)^0x80808080
def m16(n): return (perm8(0x00f4f0ee,0xeae8e4d8,n&0x07070707)+(n&0x08080808))&0xffffffff
# Table relation and carry-free byte arithmetic.
Ttab=[s8(x) for x in (0xd8,0xe4,0xe8,0xea,0xee,0xf0,0xf4,0x00)]
Etab=[s8(x) for x in (0xe8,0xf4,0xf8,0xfa,0xfe,0x00,0x04,0x10)]
for idx in range(8):
    for sg in (0,8):
        v=Ttab[idx]+(sg//8)*8
        assert (v&255)==(((Etab[idx]+sg)&255)-16)&255
for _ in range(20000):
    u=r.getrandbits(32)
    for n in (u,u>>4):
        a=twice(n); b=m16(n)
        for i in range(4): assert s8(b>>(8*i))==s8(a>>(8*i))-16
# Integer dot identity for all T/nt specializations.
def p_base(w,q): return sum(s8(twice(w[j]>>(4*side)))*s8(q[8*j+4*side+i]) for j in range(4) for side in range(2) for i in range(4))
def p_cand(w,q,T):
    dec=m16 if T<=4 else twice
    p=sum(s8(dec(w[j]>>(4*side)))*s8(q[8*j+4*side+i]) for j in range(4) for side in range(2) for i in range(4))
    return (p>>1)+(sum(s8(x) for x in q)<<3) if T<=4 else p>>1
for T in range(1,9):
    for nt in range(1,T+1):
        for _ in range(80):
            w=[r.getrandbits(32) for _ in range(4)]; q=[r.randrange(-128,128) for _ in range(32)]
            assert p_cand(w,q,T)==(p_base(w,q)>>1)
# Full row simulation: identical block FMA order and lane xor1/xor2 rank reduction.
def row(cols,T,W,Q,D,SC,cand):
    lane=[]
    for s in range(4):
        a=[0.0]*T
        for k in range(s,cols,4):
            for t in range(T):
                p=p_cand(W[k],Q[t][k],T) if cand else (p_base(W[k],Q[t][k])>>1)
                a[t]=fma(float(p),f(D[k]*SC[t][k]),a[t])
        lane.append(a)
    out=[]
    for t in range(T):
        x=[lane[s][t] for s in range(4)]
        x=[f(x[s]+x[s^1]) for s in range(4)]
        x=[f(x[s]+x[s^2]) for s in range(4)]
        out.append(x[0])
    return out
for cols in (24,42,43):
    for T in (1,2,4,6,8):
        for _ in range(3):
            W=[tuple(r.getrandbits(32) for _ in range(4)) for _ in range(cols)]
            Q=[[[r.randrange(-128,128) for _ in range(32)] for _ in range(cols)] for _ in range(T)]
            D=[2.0**r.randrange(-3,3) for _ in range(cols)]
            SC=[[f(r.random()*0.02) for _ in range(cols)] for _ in range(T)]
            assert [bits(x) for x in row(cols,T,W,Q,D,SC,False)]==[bits(x) for x in row(cols,T,W,Q,D,SC,True)]
# Shared-sum precompute mapping coverage: no division/vector MUL32.
for cols in (24,42,43):
    for cap in range(1,5):
        seen=set()
        for tid in range(256):
            k=tid
            for t in range(4):
                if t<cap and k<cols: assert (t,k) not in seen; seen.add((t,k))
                k=0xffffffff if k<cols else (k-cols)&0xffffffff
        assert seen=={(t,k) for t in range(cap) for k in range(cols)}
for side in ('up','down'):
    g=Path(side+'.gate').read_text()
    assert 'PASS' in g and 'FAIL' not in g and ' 0     0     0  PASS' in g
print('PASS: decode bias exact; 32-weight dots exact T=1..8; fp32 FMA/rank bit-equal; shared-sum coverage; gates PASS')
