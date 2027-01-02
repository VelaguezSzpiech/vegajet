"""ref_dist.py ARM=DIR[:PREFIX]...: logits of en, de, code, tool against the CPU reference (ref/golden/exact), all positions both have."""
import sys, numpy as np
from hyg_layers import recs
G='/srv/dev-bulk/builds/hy41/ref/golden/exact'; tot={}
for c in('en','de','code','tool'):
    g={p:v.astype('f8') for n,l,p,_,_,v in recs(f'{G}/{c}.hyg',lambda n,l,p:n=='logits')}; line=[]
    for a in sys.argv[1:]:
        n,d=a.split('='); d,_,pre=d.partition(':'); x={p:v for q,l,p,_,_,v in recs(f'{d}/{pre}{c}.hyg',lambda q,l,p:q=='logits')}; P=sorted(set(g)&set(x))
        e=np.array([np.linalg.norm(x[p]-g[p])/np.linalg.norm(g[p]) for p in P]); m=max((abs(x[p]-g[p]).max() for p in P),default=0); t=sum(int(x[p].argmax()!=g[p].argmax()) for p in P); tot.setdefault(n,[]).extend(e)
        line.append(f'{n}: geo {np.exp(np.log(e).mean()):.2e} max {e.max():.2e} diff {m:.3f} tokens {t}')
    print(c,len(P),'positions |',' | '.join(line))
for n,e in tot.items(): print(n,len(e),'geometric mean %.3e median %.3e'%(np.exp(np.log(e).mean()),np.median(e)))
