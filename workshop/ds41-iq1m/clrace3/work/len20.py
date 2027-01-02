"""What the step logs of the 20 held-out texts allow: only shorter lengths than the ones run (what longer ones would have kept is unknown, drafts were not recorded).
Fit on the texts of one half, test on the other. DERIVED, first order: tokens lost by a shorter step are bought back at the arm's own rate."""
import re,collections,itertools,statistics as s
D={}
for f in(1,2):
    for l in open(f'../../main/work/cards/adapt2_{f}.log'):
        m=re.match(r'SPEC STEP (\S+) (\S+) s=\d+ rows=(\d+) keep=(\d+) wall=([\d.]+)ms',l)
        if m: D.setdefault(m[1],{}).setdefault(m[2],[]).append((int(m[3]),int(m[4]),float(m[5])))
for arm,a in D.items():
    if arm=='plain': continue
    tx=sorted(a); H=(tx[0::2],tx[1::2])
    for no,(F,T) in enumerate((H,H[::-1])):
        cost={r:s.mean(w for t in F for q,_,w in a[t] if q==r) for r in range(2,7)}; cost[1]=s.mean(w for t in F for q,_,w in a[t] if q==1 and w>13.8) # one row after a draft
        def gain(X,m): # ms per token
            tok=sum(k for t in X for _,k,_ in a[t]); lam=sum(w for t in X for *_,w in a[t])/tok
            return sum((cost[r]-cost[m[r]])-lam*(k-min(k,m[r])) for t in X for r,k,_ in a[t] if m[r]<r)/tok,lam
        maps=[dict(zip(range(1,7),(1,)+x)) for x in itertools.product(*[range(1,r+1) for r in range(2,7)])]
        b=max(maps,key=lambda m:gain(F,m)[0]); (gf,lf),(gt,lt)=gain(F,b),gain(T,b)
        print(f'{arm} half {no+1}: best map {b}  fit {1000/lf:.1f} -> {1000/(lf-gf):.1f} | TEST {1000/lt:.1f} -> {1000/(lt-gt):.1f} tok/s')
