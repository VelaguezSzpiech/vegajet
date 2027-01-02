#!/usr/bin/env python3
"""pair.py TRACE ROWS ARM s0 s1 s2 [pub]: O_A+O_B of cards 0,1,2 take s us less together; pub: p2p_pub of cards 1,2 falls into O_B with that many us left"""
import sys,statistics as st
F,R,ARM=sys.argv[1:4]; S=[float(v) for v in sys.argv[4:7]]; pub=float(sys.argv[7]) if len(sys.argv)>7 else None; SRC=open('/srv/dev/projects/ds41-iq1m/clattn/work/dagbase.py').read()
sys.argv=['d',F,R,ARM]; exec(SRC)
allq=lambda q,i:True; d=[]
for x in res:
    N,dep,pure,role,Q,T,first,ht,by=build(x); P=dict(pure)
    for r in range(3):
        for l in range(40):
            c=by[r,l,'chain']; m=[i for i,k in enumerate(c) if k.n.startswith('csa')]
            if not m: continue
            o=[k for k in c[m[0]+1:] if k.n.startswith('dense_q5k_r')][:2]
            P[o[1]]-=S[r]
            if pub is not None and r:
                p=[k for k in c[m[0]+1:] if k.n.startswith('p2p_pub')][:1]
                for k in p: P[k]=min(P[k],pub)
    a=span(N,dep,pure,Q,first,allq)[0]; b=span(N,dep,P,Q,first,allq)[0]; d.append(b-a)
print(sys.argv, S, pub, 'mean %.0f min %.0f max %.0f us'%(st.mean(d),min(d),max(d)))
