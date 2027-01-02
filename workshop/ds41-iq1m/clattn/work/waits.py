#!/usr/bin/env python3
"""waits.py TRACE: first wait of cards 1 and 2 in every one-row layer: how long, what card 0 does then, how much of it is on the critical path."""
import sys,collections,statistics as st
F=sys.argv[1]; sys.argv=['d',F,'1','0']; exec(open('/srv/dev/projects/ds41-iq1m/clattn/work/dagbase.py').read())
allq=lambda q,i:True
for x in res:
    N,dep,pure,role,Q,T,first,ht,by=build(x)
    # critical nodes in the measured timeline: walk back from the last launch over the latest-ending predecessor
    qp={}
    for q in Q.values():
        q=[k for k in q if k.s is not None]
        for a,b in zip(q,q[1:]): qp[b]=a
    k=max(N,key=lambda k:k.e); crit=[]
    while k is not None:
        ps=[p for p,_ in dep[k]]+([qp[k]] if k in qp else []); ps=[p for p in ps if p.e<=k.e and p is not k]
        p=max(ps,key=lambda p:p.e,default=None); crit.append((k,max(k.s,p.e if p else k.s),k.e)); k=p
    tot={1:0,2:0}; pre=0; cov=collections.Counter(); inc=collections.Counter()
    for l in range(40):
        for r in (1,2):
            c=by[r,l,'chain']; w=next(k for k in c if k.n=='p2p_wait_m6'); tot[r]+=w.e-w.s
            for k,a,b in crit:
                o=min(b,w.e)-max(a,w.s)
                if o>0: cov[r,'card0' if k.r==0 else 'cards1,2']+=o; inc[r,k.n+('' if k.r==0 else ' rP')]+=o
    print(f'step {T:.0f} us; first wait per step: card 1 {tot[1]:.0f}, card 2 {tot[2]:.0f}; overlap with critical launches:',{k:round(v) for k,v in cov.items()})
    print('  card 1 meanwhile on the critical path:',[(n,round(v)) for (r,n),v in inc.most_common(20) if r==1][:9])
    w2=[(by[r,l,'chain'],r) for l in range(40) for r in (1,2)]; o={1:0,2:0}
    for c,r in w2:
        ws=[k for k in c if k.n=='p2p_wait_m6']; o[r]+=sum(k.e-k.s for k in ws[1:])
    print('  later waits per step:',{r:round(v) for r,v in o.items()})
    b=span(N,dep,pure,Q,first,allq)[0]+ht
    fr=lambda k:k.r==0 and role.get(k)=='front'
    for n,f in [('card 0 front free',lambda k,v:0 if fr(k) else v),('front in a third, free exchange',lambda k,v:v/3 if fr(k) else v),
      ('q_a+KV third + 6 us exchange',lambda k,v:v/3+6 if k.n=='mixpair_qa' else v),('q_a+KV half + 6',lambda k,v:v/2+6 if k.n=='mixpair_qa' else v),
      ('post_y first -4',lambda k,v:v-4 if fr(k) and k.n.startswith('post_y') else v),('post_y second -4',lambda k,v:v-4 if not fr(k) and k.n.startswith('post_y') else v),
      ('mixpair_qa as dense part only (16)',lambda k,v:16 if k.n=='mixpair_qa' else v)]:
        print(f'  {n:40} {span(N,dep,{k:f(k,v) for k,v in pure.items()},Q,first,allq)[0]+ht-b:+6.0f} us')
    print('  front mean us:',{n:(round(st.mean(v),1),len(v)) for n,v in ((n,[pure[k] for k in N if fr(k) and k.n==n]) for n in {k.n for k in N if fr(k)}) if v})
