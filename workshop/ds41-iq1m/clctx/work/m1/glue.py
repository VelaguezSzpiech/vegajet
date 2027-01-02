"""glue.py TRACE : every glue launch of the one-row step by card, stage and neighbours: launches per step, own time, and what the step gains when only this kind goes to a residual cost."""
import sys
f=sys.argv[1]; s=open('m1/whatif.py').read(); a=s.index("    rc=lambda k:"); src=s[:a].replace("f=sys.argv[1]; src=","src=")
K=None
import collections,statistics as st
AA=collections.defaultdict(list); GG=collections.defaultdict(list); R={'copy':0.,'push':1.,'wait':1.5}
body='''
    kind=lambda k:'copy' if k.n=='kfd_memcpy_u32' else 'push' if k.n in('p2p_pub_m6','gtt_pub_m6') else 'wait' if k.n=='p2p_wait_m6' else None
    tag={}
    for r,q in Q.items():
        q=[k for k in q if k.s is not None]
        for i,k in enumerate(q):
            if kind(k) and 0<=k.layer<40:
                sh=lambda z:z.n.replace('_m6','').replace('dense_q5k','q5k')
                tag[k]=('card 0' if r==0 else 'cards 1,2',kind(k),(sh(q[i-1]) if i else '-')+' > '+k.n.replace('_m6','')+' > '+(sh(q[i+1]) if i+1<len(q) else '-'))
    c=collections.Counter(tag.values())
    for t in c: AA[t].append((c[t]/(2 if t[0]!='card 0' else 1),st.mean(pure[k] for k in tag if tag[k]==t)))
    def g(sel,name):
        p2={k:(min(v,R[kind(k)]) if k in tag and sel(tag[k],k) else v) for k,v in pure.items()}
        GG[name].append(base-span(N,dep,p2,Q,first,allq)[0]-ht)
    for t in c: g(lambda u,k,t=t:u==t,t)
    for kd in R: g(lambda u,k,kd=kd:u[1]==kd,('all','%s to %.1f us'%(kd,R[kd]),''))
    g(lambda u,k:True,('all','everything to its residual','')); g(lambda u,k:k.part=='routed',('all','only the routed (host enqueued) part','')); g(lambda u,k:k.part!='routed',('all','only the prebuilt chain',''))
'''
sys.argv=['x',f]; exec(compile(src+body,'g','exec'))
for t,v in sorted(GG.items(),key=lambda x:-st.mean(x[1]))[:26]:
    z=AA.get(t); print(f"{st.mean(v):6.0f} us  {t[0]:9s} {t[1]} {t[2]}"+(f"   x{st.mean(q[0] for q in z):.0f}, {st.mean(q[1] for q in z):.1f} us each" if z else ''))
