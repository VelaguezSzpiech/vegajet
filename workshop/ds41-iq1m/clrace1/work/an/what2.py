#!/usr/bin/env python3
"""what.py TRACE: one row, router rows cut over the three cards (a) and q_b of card 0 in selector layers done by cards 1, 2 (b).
Measured launch times, true data dependencies, queue order kept. Times of new launches are parameters."""
import sys,runpy,statistics as st,collections
t=sys.argv[1]; sys.argv=['dag',t,'1','0']; G=runpy.run_path('dagbase.py'); build,span,res=G['build'],G['span'],G['res']
class K:
    def __init__(s,n,r,l): s.n=n;s.r=r;s.layer=l;s.part='chain';s.hdr=1<<8;s.s=s.e=0.;s.pubs=[];s.enq=0.
    def __repr__(s): return s.n
allq=lambda q,i:True
def run(x,rt=None,qb=None,push=7.5,mv=(12.,12.),rk=(0,2),host=None,gu=None,qa=None,pair=0.):
    N,dep,pure,role,Q,T,first,ht,by=build(x)
    N=list(N); D=collections.defaultdict(list,{k:list(v) for k,v in dep.items()}); P=dict(pure); Q={r:[k for k in q if k.s is not None] for r,q in Q.items()}
    if rt:
        for l in range(40):
            R=[k for k in by[1,l,'chain'] if k.n.startswith('bf16_row1_pub')]
            if not R: continue
            R=R[0]; P[R]=rt; new=[]
            for r in rk:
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
    for l in range(40):
        if gu is not None:       # shared gate/up rows of card 1 moved to cards 0 and 2: card 1 g1 us, others +g2, result push 5 us
            g1,g2=gu; m={r:next(k for k in by[r,l,'chain'] if k.n in('mixpair_gu','dense_q5k_gu_row1')) for r in (0,1,2)}
            P[m[1]]=g1; P[m[0]]+=g2; P[m[2]]+=g2; dn=by[1,l,'chain'][by[1,l,'chain'].index(m[1])+1]; D[dn]+=[(m[0],1.),(m[2],1.)]
        if qa is not None:       # q_a+KV launch of card 0 takes qa us less
            k=next((k for k in by[0,l,'chain'] if k.n.startswith('mixpair_qa')),None)
            if k: P[k]-=qa
        for r in (0,1,2):
            for i,k in enumerate(by[r,l,'routed']):
                if host is not None: D[k]=[(p,min(g,host) if g>0 else g) for p,g in D[k]]
                if pair and (k.n.startswith('down_') or i==0): P[k]=max(0.,P[k]-pair)
    e,p=span(N,D,P,Q,first,allq,True); return e+ht
B=[run(x) for x in res]; b=st.mean(B); print('check',round(b))
T=[('router halves 7.5 on 1,2',dict(rt=7.5,rk=(2,))),('router halves 6.5 on 1,2',dict(rt=6.5,rk=(2,))),('routing without host, 2 us',dict(host=2.)),('  5 us',dict(host=5.)),
('shared gate/up off card 1',dict(gu=(1.,6.))),('  half of it',dict(gu=(9.,3.))),('host 2 + shared off card 1',dict(host=2.,gu=(1.,6.))),('host 2 + half',dict(host=2.,gu=(9.,3.))),('host 2 + router halves 7',dict(host=2.,rt=7.,rk=(2,))),
('host 2 + router halves + half gu',dict(host=2.,rt=7.,rk=(2,),gu=(9.,3.))),('qa -6',dict(qa=6.)),('qb moved',dict(qb=1,mv=(10.,10.),push=5.)),('qb moved + qa -6 + host 2 + router halves',dict(qb=1,mv=(10.,10.),push=5.,qa=6.,host=2.,rt=7.,rk=(2,)))]
for name,a in T: print(f'{name:46s} {st.mean(run(x,**a) for x in res)-b:+7.0f}')
