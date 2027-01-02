import sys,statistics as st
F,R,ARM=sys.argv[1:4]; SRC=open('/srv/dev/projects/ds41-iq1m/clattn/work/dagbase.py').read()
sys.argv=['d',F,R,ARM]; exec(SRC); allq=lambda q,i:True
def run(S,pub,q):   # S: O_A+O_B saved per card, pub: us left, q: q_b saved per card
    d=[]
    for x in res:
        N,dep,pure,role,Q,T,first,ht,by=build(x); P=dict(pure)
        for r in range(3):
            for l in range(40):
                c=by[r,l,'chain']; m=[i for i,k in enumerate(c) if k.n.startswith('csa')]
                if not m: continue
                o=[k for k in c[m[0]+1:] if k.n.startswith('dense_q5k_r')][:2]; P[o[1]]-=S[r]
                b=[k for k in c[:m[0]] if k.n.startswith('dense_q5k_r')][-1]; P[b]-=q[r]
                if pub is not None and r:
                    for k in [k for k in c[m[0]+1:] if k.n.startswith('p2p_pub')][:1]: P[k]=min(P[k],pub)
        d.append(span(N,dep,P,Q,first,allq)[0]-span(N,dep,pure,Q,first,allq)[0])
    return round(st.mean(d))
for a in [((1,3.9,1.5),0,(0,0,0)),((3,5.9,3.5),0,(0,0,0)),((0,0,0),None,(8,2,11)),((0,0,0),None,(10,4,13)),((0,0,0),None,(6,2,8)),((1,3.9,1.5),0,(8,2,11)),((3,5.9,3.5),0,(8,2,11)),((3,5.9,3.5),0,(10,4,13)),((3,5.9,3.5),0,(10,-2,13))]: print(a,run(*a))
