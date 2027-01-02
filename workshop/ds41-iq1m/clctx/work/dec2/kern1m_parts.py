"""kern1m_parts.py : what the measured gain of kern1m_a is made of, by rows per step. us per step without the wait for experts from RAM, mean of all steps of an arm (MEASURED step lines); differences DERIVED.
staging = old arm of kern1m_a; long4 = arms with today's set plus the four long-context switches 0x702000000000000 (comb1m_a, comb1m_b: 36 slots, no p8); ship = new arm of kern1m_a; ship+p8 = new arm of comb1m."""
import re
from statistics import mean
W='/srv/dev/projects/ds41-iq1m/'; C=W+'clprefill/work/cards/comb1m_'; K=W+'clctx/work/cards/kern1m_a.log'
STEP=re.compile(r'^SPEC STEP (\S+?)(?:-sametext)? (\S+) s=(\d+) rows=(\d) keep=\d+ wall=([\d.]+)ms .*? ram=(\d+) ram_wait=(\d+)us',re.M)
def steps(files,arm,place=None):
    S={}
    for f in files:
        for a,p,s,r,w,ram,wt in STEP.findall(open(f,errors='replace').read()):
            if a==arm and (not place or p==place): S.setdefault(int(r),[]).append((float(w)*1e3,int(wt)))
    return S
P=[80,805,794,893,733,1031]  # p8 at 1M by rows, MEASURED dmodel1
f=lambda S,r: mean(w-t for w,t in S[r])
o=steps([K],'dspark-lazy-prune'); n=steps([K],'dspark-lazy-prune-new')
for label,files in (('comb1m_a, same place',[C+'a.log']),('comb1m_a and _b',[C+'a.log',C+'b.log'])):
    l=steps(files,'dspark-lazy-prune-s36'); q=steps(files,'dspark-lazy-prune-new-s188'); tot={k:0 for k in ('all','four','kern','rest','wait')}; N=sum(map(len,o.values()))
    print(f'== {label}\nrows steps staging  long4   ship | measured old-new  four switches  kernels(forecast way)  remainder')
    for r in range(1,7):
        if r not in l: print(r,'no steps with long4'); continue
        a,b,c=f(o,r),f(l,r),f(n,r); k=b-f(q,r)-P[r-1]; h=len(o[r]); print(f'{r:4} {h:5} {a:7.0f} {b:6.0f} {c:6.0f} | {a-c:8.0f} {a-b:14.0f} {k:14.0f} {a-c-(a-b)-k:16.0f}   (steps long4 {len(l[r])}, ship {len(n[r])})')
        for x,y in (('all',a-c),('four',a-b),('kern',k),('rest',a-c-(a-b)-k)): tot[x]+=y*h
    print('per step over the steps of the old arm:',', '.join(f'{x} {tot[x]/N:.0f}' for x in ('all','four','kern','rest')))
T=lambda S:sum(w for v in S.values() for w,_ in v); R=lambda S:sum(t for v in S.values() for _,t in v); c=lambda S:sum(map(len,S.values()))
print(f'whole passes, 4 each: old {T(o)/4e6:.3f} s, {c(o)/4:.1f} steps, RAM wait {R(o)/4e6:.3f} s; new {T(n)/4e6:.3f} s, {c(n)/4:.1f} steps, RAM wait {R(n)/4e6:.3f} s')
