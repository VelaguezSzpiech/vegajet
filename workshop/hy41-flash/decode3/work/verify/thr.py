"""thr.py  threshold on the product of the confidences, stored reference drafts of four texts x pass times of climb41 (MEASURED, code medians), draft step 1500. Greedy, answer never changes."""
import sys; sys.path.insert(0,'/srv/dev/projects/hy41-flash/draft/work'); import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): import draftlen as d
import numpy as np
T=[7042,9497,11115,12587]; TX=('code','en','de','tool')
prod=lambda x: lambda p,cf,c: int((np.cumprod(np.append(p[:0],1))[0]*p>=x).cumprod().sum())
two=lambda x,y,z: lambda p,cf,c: 0 if p[0]<x else 1 if p[1]<y else 2 if p[2]<z else 3
R={x:[d.run(t,3,T,1500,0,prod(x)) for t in TX] for x in (.3,.4,.5,.55,.6,.65,.7,.75,.8,.85,.9)}
print('threshold ',TX); [print(x,' '.join(f'{r[0]:6.1f} ({r[1]:.2f})' for r in v)) for x,v in R.items()]
print('accepted given the product (all positions):')
for t in TX:
    A,ok,cf=d.load(t); p=np.cumprod(cf[:,:3],1); o=np.cumprod(ok[:,:3],1); b=[0,.2,.4,.5,.6,.7,.8,.9,1.01]
    for s in range(3): print(t,'slot',s+1,' '.join(f'{lo}-{hi}: {o[m,s].mean():.2f}/{m.sum()}' for lo,hi in zip(b,b[1:]) for m in [(p[:,s]>=lo)&(p[:,s]<hi)] if m.sum()))
import itertools
G=[.3,.4,.5,.6,.7,.8,.9]; S={g:[d.run(t,3,T,1500,0,two(*g))[0] for t in TX] for g in itertools.product(G,G,G)}
base=np.array([r[0] for r in R[.8]])
for i,t in enumerate(TX):
    q=max(S,key=lambda g:sum(S[g][j]/base[j] for j in range(4) if j!=i)); print('three limits chosen without',t,q,f'{S[q][i]:.1f} against {base[i]:.1f}')
q=max(S,key=lambda g:sum(np.array(S[g])/base)); print('best on all four',q,[round(x,1) for x in S[q]])
