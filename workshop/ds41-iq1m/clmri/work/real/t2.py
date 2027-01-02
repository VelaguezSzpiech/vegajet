import sys; sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/clmri/work/real')
from sim import *
import sim
# time-split fit: splitS fit-* plus the first half of every six-domain capture; score on the unseen rest.
fit=collections.Counter()
for t in (trace(S+'fit-code/trace'),trace(S+'fit-prose/trace'))+tuple(v[:len(v)//2] for d,v in TEST.items() if not d.startswith('test')):
    for tok in t:
        for l in range(40):
            for e in tok[l]: fit[l,e]+=1
EV={d:(v if d.startswith('test') else v[len(v)//2:]) for d,v in TEST.items()}
MIX=['code','maths','prose','thinking','german','tool-calls','test-code','test-prose']
def mean(hot,slots,m,hs=1.0,pre=None):
    rs=[run(EV[d],hot,slots,m,hs) for d in MIX]
    return {k:sum(r[k] for r in rs)/len(rs) for k in rs[0]}
cap=hbytes(S315)
MAXE=max(SZ)
def cached_cap(slots): return cap-(slots-36)*MAXE
new=build(fit,cap)
dr=place(Q+'S315_draft240GiB.place')
for m in (1,6):
    print(f'--- m={m}, mean of {len(MIX)} unseen captures')
    for name,hot,slots in [('S315 now, 36 slots',S315,36),('S315, no cache',S315,0),('refit, 36 slots',new,36),
        ('refit, 0 slots',build(fit,cached_cap(0)),0),('refit, 96 slots',build(fit,cached_cap(96)),96),('refit, 192 slots',build(fit,cached_cap(192)),192),('refit, 384 slots',build(fit,cached_cap(384)),384),
        ('draft reserve 2.4 GiB (dsdense place)',dr,36),('draft reserve 7.2 GB, refit',build(fit,cap-7_200_000_000),36)]:
        r=mean(hot,slots,m); print(f'{name:40s} {fmt(r)}  experts {len(hot)}')
    base=GBPS
    for name,g,hs in [('card 1 in an x16 slot (14 GB/s)',(14,14,14),1.0),('perfect guess one layer ahead',base,1+375/HOT_US[m])]:
        sim.GBPS=g; print(f'{name:40s} {fmt(mean(new,36,m,hs))}'); sim.GBPS=base
