"""logit_max.py BASEDIR NEWDIR CASE...: largest logit difference (criterion of the proofs attn-lin and synth-gu64) and relL2 per position, new and nudge against the base."""
import sys, numpy as np, importlib.util, contextlib, io
src=open('/srv/dev/projects/hy41-flash/attn/work/nudge_ratio.py').read().split("b,n=sys.argv")[0]; exec(src)
b,n=sys.argv[1:3]
for c in sys.argv[3:]:
    (x,bx),(y,by),(z,bz)=read(f'{b}/{c}.hyg'),read(f'{b}/n{c}.hyg'),read(f'{n}/{c}.hyg'); P=sorted(x)
    d=lambda t:np.array([abs(t[p].astype(float)-x[p]).max() for p in P]); r=lambda t:np.array([np.linalg.norm(t[p].astype(float)-x[p])/np.linalg.norm(x[p]) for p in P])
    u,v=d(y),d(z); g=[np.sort(x[p])[-2:] for p in P]; gap=min(float(q[1]-q[0]) for q in g)
    print(f'{c:5} largest difference: nudge {u.max():.4f} new {v.max():.4f} ratio {v.max()/u.max():.2f} | worst relL2 nudge {r(y).max():.2e} new {r(z).max():.2e} | smallest lead of the best token {gap:.4f} | tokens changed: nudge {sum(bx[p]!=by[p] for p in P)} new {sum(bx[p]!=bz[p] for p in P)}')
    if len(sys.argv)<6: print('   nudge',' '.join(f'{q:.0e}' for q in r(y))); print('   new  ',' '.join(f'{q:.0e}' for q in r(z)))
