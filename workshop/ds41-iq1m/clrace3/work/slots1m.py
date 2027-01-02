"""slots1m.py: waits for RAM experts at long context over the number of slots, all recorded texts plus p12k. SIMULATED counts (engine's LRU; whole expert = one entry).
Routes were recorded at short context (p12k at 12.5K): that a text needs the same experts at 1M is ASSUMED. Rejected rows are not in the routes.
Same loader as place_half.py (read only). Sized = slots with the real size of the expert instead of the largest: capacity in bytes of card 0 (ideal: no gaps; classes: fixed split)."""
import json,sys
q=open('place_half.py').read(); exec(q[:q.index("T0={n:")])
siz=np.zeros(40)
for l in open(R+'dsdense/work/qual6/place/S315_draft240GiB.place'): a=l.split(); siz[int(a[0])]=int(a[2])
mb=siz*4/9/1e6; BIG=163676160/36/1e6; assert abs(mb.max()-BIG)<1e-3
P={}
for l in open('cards/routes_p12k.log'):
    m=re.match(r'FLOWL (\d+) r(\d+) n(\d+) p(\d+)((?: \d+:\S+){6})',l)
    if m: L,r,n,p=map(int,m.groups()[:4]); P.setdefault((p+r,n==1),{}).setdefault(L,[int(x.split(':')[0]) for x in m[5].split()])
def rows(sel): return np.array([[sel[p][L] for L in range(40)] for p in sorted(sel) if len(sel[p])==40])
read=rows({p:v for (p,one),v in P.items() if p<12480 and not one}); wr=rows({p:v for (p,one),v in P.items() if p>=12480 and one})
T={n:(v,min(300,len(v)//4)) for n,v in X.items()}; T['p12k']=(np.concatenate([read,wr]),len(read))
def refs(v,skip,k): # steps of k rows: ordered distinct RAM experts per layer
    out=[]
    for p in range(0,len(v)-k+1,k):
        s=[]
        for L in range(40):
            s.append([ (L,e) for e in dict.fromkeys(v[p:p+k,L].ravel().tolist()) if not H[L,e]])
        out.append((p>=skip,s))
    return out
def sim(rf,cap,cls=None,lens=None):
    """cap: slots (lens None) or MB per card with real sizes (lens = mb); cls: [(size, count)] fixed classes, smallest that fits, own LRU each"""
    miss=0;n=0;busy=0
    if cls: cs=[collections.OrderedDict() for _ in cls]
    c=collections.OrderedDict(); used=0.
    for on,s in rf:
        n+=on
        for L in range(40):
            for k in s[L]:
                if cls:
                    fit=[i for i,(z,_) in enumerate(cls) if z>=mb[L]-1e-6]; h=[i for i in fit if k in cs[i]]
                    if h: cs[h[0]].move_to_end(k); cs[h[0]][k]=(on,n); continue
                    miss+=on; i=next((i for i in fit if len(cs[i])<cls[i][1]),fit[0])
                    if len(cs[i])>=cls[i][1]: cs[i].popitem(False)
                    cs[i][k]=1; continue
                w=1. if lens is None else lens[L]
                if k in c: c.move_to_end(k); continue
                miss+=on
                while used+w>cap+1e-9: _,z=c.popitem(False); used-=z
                c[k]=w; used+=w
    return miss/max(1,n)
def kind(n): return 'p12k' if n=='p12k' else 'long' if n.startswith('long') else 'other language' if re.search(r'(^|_)(de|fr|es|it|pt)_',n) else 'English short'
if __name__=='__main__':
    kinds=['p12k','long','English short','other language']; print({k:sum(kind(n)==k for n in T) for k in kinds}, 'slot MB card 0: %.3f'%BIG)
    RF={k:{n:refs(v,s,k) for n,(v,s) in T.items()} for k in(1,2,3,4,6)}
    def line(name,f):
        r={n:f(n) for n in T}; print(name,'|',' | '.join('%s %.2f'%(k,np.mean([r[n] for n in T if kind(n)==k])) for k in kinds),'| median %.2f worst %.2f'%(np.median(list(r.values())),max(r.values())),flush=True); return r
    print('RAM experts per STEP of k consecutive words')
    for k in(1,2,3,4,6):
        for z in(36,60,72,100,150,188,236): line(f'rows {k} slots {z:3}',lambda n:sim(RF[k][n],z))
    print('same card memory, slot as big as the expert (no gaps)')
    for k in(1,3):
        for z in(36,72,100,150,188,236): line(f'rows {k} memory of {z:3} slots = {z*BIG:.0f} MB, sized',lambda n:sim(RF[k][n],z*BIG,lens=mb))
