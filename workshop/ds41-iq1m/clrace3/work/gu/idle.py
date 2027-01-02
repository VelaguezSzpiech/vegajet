"""idle.py: time without a launch around the routed launches (MEASURED stamps, 25 MHz): gate/up -> Down and Down -> next launch on the same card; waiting of the first card for the slowest."""
import collections as C,statistics as st
for f,arm in (('/srv/dev-bulk/builds/ds41-iq1m-astra/r2/work/traces/targetrows2.p1200.tsv',''),('/srv/dev-bulk/builds/ds41-iq1m-astra/r2/work/traces/targetrows2.p1047856.tsv',''),('/srv/dev/projects/ds41-iq1m/clctx/work/traces/comb2.p1200.tsv',''),('/srv/dev/projects/ds41-iq1m/clctx/work/traces/comb2.p1047920.tsv','')):
    S=C.defaultdict(list)
    for l in open(f):
        q=l.split('\t') if '\t' in l else l.split()
        if q[0]=='P': S[q[1],q[2]].append((int(q[3]),q[4].split('@')[0],int(q[10]),int(q[11])))
    n=len({k[0] for k in S}); a=C.Counter(); c=C.Counter()
    for k,L in S.items():
        L.sort()
        for x,y in zip(L,L[1:]):
            g=lambda z:'iq1m_gu_' in z[1] and 'split' not in z[1]; d=lambda z:'iq1m_down' in z[1]; idle=max(0,(y[2]-x[3])/25)
            kind='gate/up -> gate/up or Down' if g(x) and (g(y) or d(y)) else 'Down -> Down or gate/up' if d(x) and (d(y) or g(y)) else 'into the first gate/up' if g(y) else 'after the last Down' if d(x) else None
            if kind: a[kind]+=idle; c[kind]+=1
    print(f.split('/')[-1],'steps',n,{k:(round(c[k]/n/3,1),round(a[k]/n/3,1)) for k in a},'(launch borders, us idle) per step and card')
