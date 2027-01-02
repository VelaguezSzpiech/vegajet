"""spread.py: spread of the one-bit nudge. code: 9 nudges (value 0 from real26a, 8 others from real26c) and gu64 (real26b) against the base; other texts: 2 nudges."""
import glob, os, numpy as np
from hyg_layers import recs
D='/srv/dev-bulk/builds/hy41/synth/dumps'
def L(f): return {(n,l,p):v for n,l,p,_,_,v in recs(f,lambda n,l,p:n in('logits','ffn_moe_topk'))}
def show(name,B,X):
    P=sorted(p for n,l,p in B if n=='logits'); d=np.array([abs(X['logits',-1,p]-B['logits',-1,p]).max() for p in P]); r=np.array([np.linalg.norm(X['logits',-1,p]-B['logits',-1,p])/np.linalg.norm(B['logits',-1,p]) for p in P])
    fl=[(p,l) for n,l,p in B if n=='ffn_moe_topk' and set(B[n,l,p])!=set(X[n,l,p])]; t=sum(int(B['logits',-1,p].argmax()!=X['logits',-1,p].argmax()) for p in P)
    print(f'{name:12} largest difference {d.max():.4f} at {P[d.argmax()]} | relL2 median {np.median(r):.1e} max {r.max():.1e} | flips {len(fl)} {"with L34 at 33" if (33,34) in fl else ""} | tokens changed {t}'); return d.max()
for c in('code','en','de','tool','zero','own'):
    B=L(f'{D}/real26a/{c}.hyg'); print('==',c); v=[show('nudge 0',B,L(f'{D}/real26a/n{c}.hyg'))]
    if c=='code' and os.path.exists(f'{D}/real26c/code.hyg'): show('base again',B,L(f'{D}/real26c/code.hyg'))
    for f in sorted(glob.glob(f'{D}/real26c/{c}_n*.hyg'),key=lambda f:int(f.split('_n')[-1][:-4])): v.append(show('nudge '+f.split('_n')[-1][:-4],B,L(f)))
    g=show('gu64',B,L(f'{D}/real26b/{c}.hyg')); print(f'   gu64 / nudge: smallest {g/max(v):.2f}, median {g/np.median(v):.2f}, largest {g/min(v):.2f} over {len(v)} nudges')
