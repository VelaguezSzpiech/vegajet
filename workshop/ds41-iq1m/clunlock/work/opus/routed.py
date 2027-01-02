"""Routed kernels in the mega6 trace: groups per layer, us. Read only. Arg: tsv."""
import sys,statistics as st
from collections import defaultdict
cur=None; pk=defaultdict(list)
for l in open(sys.argv[1]):
    t=l.rstrip('\n').split('\t')
    if t[0]=='M': cur=(int(t[1]),int(t[2]))
    elif t[0]=='P' and t[4]!='BARRIER' and int(t[1])//1000==0:
        pk[cur+(int(t[2]),)].append((int(t[10]),int(t[11]),t[4].replace('@vram','').replace('vj_ds41_iq1m_',''),t[5]+'x'+t[6],t[8]))
R=('gu_','down_m')
def isr(n): return n.startswith(R)
for m in (1,6):
    agg=defaultdict(list); per=defaultdict(lambda: defaultdict(float)); nst=0
    lay=defaultdict(list)
    for (s,mm,r),q in pk.items():
        if mm!=m: continue
        q.sort(); L=-1; prev=False; g=[]
        for a,b,n,grid,h in q:
            if isr(n):
                if not prev: L+=1; lay[r,L].append([])
                lay[r,L][-1].append((n,grid,(b-a)/25,a/25,b/25))
                per[r,n][s]+=(b-a)/25; prev=True
            else: prev=False
    print('m',m,'layers',{r:max(L for rr,L in lay if rr==r)+1 for r in range(3)})
    for r in range(3):
        tot=0
        for (rr,n),d in sorted(per.items()):
            if rr==r: v=st.mean(d.values()); tot+=v; print(' r',r,f'{n:28s} {v:8.1f}')
        print(' r',r,'sum',round(tot,1))
    if len(sys.argv)>2:
        for L in range(40):
            for r in range(3):
                x=lay[r,L]
                if x and len(x[0]): 
                    span=st.median([g[-1][4]-g[0][3] for g in x])
                    print(L,r,round(span,1),' '.join(f'{n[:22]}:{gr}:{d:.1f}' for n,gr,d,_,_ in x[-1]))
