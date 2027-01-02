#!/usr/bin/env python3
"""rowrule2.py   how many rows to check with the C(k) of rmc1 (k = 4 with @rmc, 2 and 3 without). One limit for the product of confidences, or one per row.
Limits are chosen on the OTHER texts, judged on each text. DERIVED from recorded acceptance."""
import sys, itertools; sys.path.insert(0,'/srv/dev/projects/hy41-flash/ffn/work/verify'); sys.argv=['x']
import numpy as np, policy as P
T=P.load(); C={1:7.76,2:10.55,3:13.21,4:15.26}; dr=1.44+.05; P.PLAIN0=C[1]
def rule(t2,t3,t4):
    def f(x,a):
        p=np.cumprod(x.conf[a][:3]); return 'd',0 if p[0]<t2 else 1 if p[1]<t3 else 2 if p[2]<t4 else 3
    return f
def jump(t2,t4):                      # one, two or four rows
    def f(x,a):
        p=np.cumprod(x.conf[a][:3]); return 'd',0 if p[0]<t2 else 1 if p[1]<t4 else 3
    return f
sp=lambda X,f:(lambda r:1e3*r[0]/r[1])(P.play(X,f,C,dr,4))
one=lambda X,f:(lambda r:1e3*r[0]/r[1])(P.play(X,f,C,dr,8))
G=[.3,.4,.5,.6,.65,.7,.75,.8,.85,.9,.95]
F={'one limit':[(rule(t,t,t),(t,)) for t in G],'limit per row':[(rule(*t),t) for t in itertools.product(G[2:],G[1:],G)],'1, 2 or 4 rows':[(jump(*t),t) for t in itertools.product(G[2:],G)]}
print('C(k)',C,'draft',dr); base={n:one([T[n]],rule(.8,.8,.8)) for n in T}
hm=lambda v:len(v)/sum(1/x for x in v)
print('fixed 0.80      ',{n:round(v,1) for n,v in base.items()},'mean %.1f'%hm(base.values()))
for name,L in F.items():
    out={}; ch={}
    for n in T:
        tr=[T[o] for o in T if o!=n]; f,t=max(L,key=lambda q:sp(tr,q[0])); out[n]=one([T[n]],f); ch[n]=t
    print(f'{name:16}',{n:round(v,1) for n,v in out.items()},'mean %.1f'%hm(out.values()),ch)
f,t=max(F['limit per row'],key=lambda q:sp([T['tool'],T['de']],q[0])); print('per row, chosen on tool + de only',t,{n:round(one([T[n]],f),1) for n in ('en','code')})
print('most possible: all drafts right %.0f'%(4e3/(C[4]+dr)))
