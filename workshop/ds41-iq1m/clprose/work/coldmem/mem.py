"""mem.py: what is card memory worth in a draft run? Replay of recorded expert routes, texts not used for ranking. Residents 3/3/3, RAM experts 4/2/3 or 3/2/4 blocks.
Base: S315_draft240GiB.place, 236 slots (36 + about 200 lent from the empty context memory). Extra GB per card go to the RAM experts used most in the fit captures."""
import sys,collections,re
from pathlib import Path
P=Path('/srv/dev/projects/ds41-iq1m'); sys.path.insert(0,str(P/'main/src/tools'))
from ram_replay import sizes
SZ=sizes(str(P/'meta/iq1s_allocation.txt')); G=(12.98,6.85,12.98)
def tr(p):
    R=collections.defaultdict(dict)
    for x in open(p): a=list(map(int,x.split())); R[a[0]][a[1]]=a[2:]
    return [[R[k][l] for l in range(40)] for k in sorted(R)]
Q=P/'dsdense/work/qual6/place'; fit=[(n,tr(Q/n/'trace')) for n in ('prose','code','german','maths','thinking','tool') if (Q/n/'trace').exists()]
hot={(int(a),int(b)) for a,b,_,h in (x.split() for x in open(Q/'S315_draft240GiB.place')) if h=='1'}
W=P/'accept/work/place30/out1'; R=collections.defaultdict(dict)
for x in open(W/'all.trace'): a=list(map(int,x.split())); R[a[0]][a[1]]=a[2:]
seg={a[0]:(int(a[1]),int(a[2])) for a in (x.split() for x in open(W/'segments'))}
docs={n[5:]:[[R[f+p][l] for l in range(40)] for p in range(k)] for n,(f,k) in seg.items() if n.startswith('full@')}
nat=[n for n in docs if not re.search('code|math|tech|tool|technical|multi',n)]; docs={n:docs[n] for n in nat}
long={'test-prose(1200)':tr(P/'iq1s/work/splitS/test-prose/trace')}
cnt=collections.Counter()
for n,t in fit:
    w=1/len(t)
    for tok in t:
        for l,es in enumerate(tok):
            for e in es: cnt[l,e]+=w
cold=sorted(((l,e) for l in range(40) for e in range(384) if (l,e) not in hot),key=lambda k:-cnt[k]/SZ[k[0]])
def cost(l,ks):
    b=[0,0,0]
    for e in ks:
        for r,s in enumerate((3,2,4) if e&1 else (4,2,3)): b[r]+=SZ[l]*s/9
    return max(b[r]/(G[r]*1e3) for r in range(3))
def sim(t,H,m,slots,skip=0):
    C=collections.OrderedDict(); ms=[]; mi=[]
    for i in range(0,len(t)-m+1,m):
        u=n=0
        for l in range(40):
            new=[]
            for e in sorted({e for x in t[i:i+m] for e in x[l]}):
                if (l,e) in H: continue
                if (l,e) in C: C.move_to_end((l,e))
                else:
                    new.append(e); C[l,e]=1
                    if len(C)>slots: C.popitem(False)
            if new: u+=cost(l,new); n+=len(new)
        ms.append(u/1e3); mi.append(n)
    k=skip//m; return sum(ms[k:])/len(ms[k:]),sum(mi[k:])/len(mi[k:])
print('fit captures',[(n,len(t)) for n,t in fit],'natural held-out texts',len(docs),'cold',len(cold))
def table(name,H,slots):
    o=[]
    for m in (1,2,6):
        v=[sim(t,H,m,slots,16) for t in docs.values()]; o.append('%.2f ms (%.1f)'%(sum(x[0] for x in v)/len(v),sum(x[1] for x in v)/len(v)))
    x=sim(long['test-prose(1200)'],H,1,slots,100); y=sim(long['test-prose(1200)'],H,6,slots,102); print('%-44s PCIe per step (experts), 22 texts, rows 1/2/6: %s | long text 1/6: %.2f %.2f'%(name,' '.join(o),x[0],y[0]),flush=True)
if __name__=='__main__':
    for s in (36,236,336): table(f'base, {s} slots',hot,s)
    for gb in (.25,.5,1.,1.5,2.45):
        H=set(hot); left=gb*1e9*3
        for k in cold:
            if left<SZ[k[0]]: break
            H.add(k); left-=SZ[k[0]]
        table(f'+{gb} GB per card for residents ({len(H)-len(hot)})',H,236)
