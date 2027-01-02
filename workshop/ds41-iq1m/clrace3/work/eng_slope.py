"""Is the wait for Engram rows hidden behind layer 0? Slope of the step time over that wait: 1 = the step gets longer by all of it, 0 = hidden. MEASURED steps, DERIVED slope."""
import re,numpy as np,glob
X={}
for f in ['cards/drafttrace1.log','../../main/work/cards/adapt2_1.log','../../main/work/cards/adapt2_2.log']:
    for l in open(f):
        m=re.match(r'SPEC STEP (\S+) (\S+) s=(\d+) rows=(\d+) keep=\d+ wall=([\d.]+)ms target=([\d.]+)ms eng=([\d.]+)ms\(pf=([\d.]+),l1=([\d.]+)',l)
        if m and int(m[3])>1: X.setdefault(int(m[4]),[]).append((m[2]+m[1],float(m[6])+float(m[7]),float(m[9])))
rng=np.random.default_rng(0)
for r,v in sorted(X.items()):
    t=np.array([x[1] for x in v]);e=np.array([x[2] for x in v]);g=np.array([hash(x[0]) for x in v])
    for u in set(g): t[g==u]-=np.median(t[g==u])
    out=[]
    for lo,hi in((0,.3),(.3,.6),(.6,1.2)):
        k=(e>=lo)&(e<hi); out.append(f'{lo}-{hi}: n {k.sum()} {np.median(t[k]) if k.sum() else 0:+.2f}')
    k=(e<1.5)&(abs(t)<4)
    def sl(i): return np.polyfit(e[i],t[i],1)[0]
    i=np.where(k)[0]; b=[sl(rng.choice(i,len(i))) for _ in range(300)]
    print(f'rows {r}: n {len(v)} wait median {np.median(e):.2f} slope {sl(i):.2f} [{np.percentile(b,5):.2f} .. {np.percentile(b,95):.2f}] | step against its text by wait:',' ; '.join(out))
