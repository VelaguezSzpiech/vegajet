#!/usr/bin/env python3
"""what.py TRACE: one row, router rows cut over the three cards (a) and q_b of card 0 in selector layers done by cards 1, 2 (b).
Measured launch times, true data dependencies, queue order kept. Times of new launches are parameters."""
import sys,runpy,statistics as st,collections
t=sys.argv[1]; sys.argv=['dag',t,'1','0']; G=runpy.run_path('dagbase.py'); build,span,res=G['build'],G['span'],G['res']
class K:
    def __init__(s,n,r,l): s.n=n;s.r=r;s.layer=l;s.part='chain';s.hdr=1<<8;s.s=s.e=0.;s.pubs=[];s.enq=0.
    def __repr__(s): return s.n
allq=lambda q,i:True
def run(x,rt=None,qb=None,push=7.5,mv=(12.,12.)):
    N,dep,pure,role,Q,T,first,ht,by=build(x)
    N=list(N); D=collections.defaultdict(list,{k:list(v) for k,v in dep.items()}); P=dict(pure); Q={r:[k for k in q if k.s is not None] for r,q in Q.items()}
    if rt:
        for l in range(40):
            R=[k for k in by[1,l,'chain'] if k.n.startswith('bf16_row1_pub')]
            if not R: continue
            R=R[0]; P[R]=rt; new=[]
            for r in (0,2):
                sh=next(k for k in by[r,l,'chain'] if k.n in('mixpair_gu','dense_q5k_gu_row1')); n=K('router part',r,l); n.s=sh.s
                D[n]=list(D[sh]); D[sh]=[(n,0.)]; P[n]=rt; Q[r].insert(Q[r].index(sh),n); N.append(n); new.append(n)
            for r in (0,1,2):
                for k in by[r,l,'routed']:
                    for p,g in list(D[k]):
                        if p is R: D[k]+=[(n,g) for n in new]
    if qb:
        for l in range(40):
            c=by[0,l,'chain']
            if not any(k.n.startswith('wave_score') for k in c): continue
            cs=next(k for k in c if k.n.startswith('csa_m')); q=[k for k in c[:c.index(cs)] if k.n=='dense_q5k_row1'][-1]
            Q[0].remove(q); N.remove(q); D[cs]=[(p,g) for p,g in D[cs] if p is not q]+D[q]
            for r in (1,2):
                b=by[r,l,'chain']; o=next(k for k in b if k.n=='dense_q5k_row1'); P[o]=pure[o]+mv[r-1]
                n=K('push q',r,l); n.s=o.e; D[n]=[(o,0.)]; P[n]=push; Q[r].insert(Q[r].index(o)+1,n); N.append(n); D[cs].append((n,1.))
    e,p=span(N,D,P,Q,first,allq,True); return e+ht
B=[run(x) for x in res]; b=st.mean(B); print('check',round(b))
for name,a in [(f'router {t} us each',dict(rt=t)) for t in (5.,6.,7.,8.)]+[(f'q_b moved, extra {m}, push {p}',dict(qb=1,mv=(m,m),push=p)) for m,p in((8.,4.),(10.,5.),(12.,7.5))]+[(f'both {t} / {m} / {p}',dict(rt=t,qb=1,mv=(m,m),push=p)) for t,m,p in((6.,10.,5.),(7.,12.,7.5))]:
    print(f'{name:36s} {st.mean(run(x,**a) for x in res)-b:+7.0f}')
