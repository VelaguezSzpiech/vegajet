"""place_half.py: would another choice of the 12,615 resident experts help? SIMULATED count of RAM experts per one-row step (engine's LRU, 236 slots), recorded routes.
Today's file (S315_draft240GiB) was fitted on the six texts of dsdense/work/qual6/comb; these are always fit data here. All other texts are cut in halves, texts whole, twins together.
Same number of experts in every layer as today, so the same number and the same bytes; all 384 per layer stay available (RAM)."""
import collections,random,re,sys,numpy as np
R='/srv/dev/projects/ds41-iq1m/'
def hot(f):
    h=np.zeros((40,384),bool)
    for l in open(f): a,b,_,x=l.split()[:4]; h[int(a),int(b)]=x=='1'
    return h
H=hot(R+'dsdense/work/qual6/place/S315_draft240GiB.place'); assert H.sum()==12615; per=H.sum(1)
def load(d):
    T=collections.defaultdict(dict)
    for l in open(R+d+'/all.trace'):
        a=list(map(int,l.split())); T[a[0]][a[1]]=a[2:8]
    out={}
    for l in open(R+d+'/segments'):
        n,s,k=l.split()[:3]; s,k=int(s),int(k)
        if k<60: continue
        rows=[p for p in range(s,s+k) if len(T[p])==40]
        out[n]=np.array([[T[p][L] for L in range(40)] for p in rows]) # word, layer, 6
    return out
base=load('dsdense/work/qual6/comb'); X={}
for d in('accept/work/place30/out1','clprose/work/coldmem/cap'):
    for n,v in load(d).items(): X.setdefault(n.replace('full@',''),v)
for n,v in load('iq1s/work/qualfast').items(): X['long-'+n]=v
def cnt(v): c=np.zeros((40,384)); [np.add.at(c[L],v[:,L].ravel(),1) for L in range(40)]; return c
C={n:cnt(v)/len(v) for n,v in X.items()}; B=[cnt(v)/len(v) for v in base.values()]
def place(cs,wb):
    s=sum(cs)/max(1,len(cs))+wb*sum(B)/len(B)+1e-6*H; h=np.zeros((40,384),bool)
    for L in range(40): h[L,np.argsort(-s[L],kind='stable')[:per[L]]]=True
    return h
def miss(v,h,slots=236):
    c=collections.OrderedDict(); m=0; skip=min(300,len(v)//4)
    for p in range(len(v)):
        for L in range(40):
            for e in v[p,L]:
                if h[L,e]: continue
                k=(L,e)
                if k in c: c.move_to_end(k); continue
                m+=p>=skip; c[k]=1
                if len(c)>slots: c.popitem(False)
    return m/(len(v)-skip)
grp=lambda n: re.sub('_(chat|thinking)$','',n).replace('long-fit','long').replace('long-test','long')
kind=lambda n: 'prose' if 'prose' in n else 'other'
T0={n:miss(v,H) for n,v in X.items()}
print(len(X),'texts; today per text:',' '.join(f'{n}:{len(X[n])}w={T0[n]:.2f}' for n in X)); print('today on its own six fit texts:',' '.join(f'{n}={miss(v,H):.2f}' for n,v in base.items()),flush=True)
G=sorted({grp(n) for n in X}); rnd=random.Random(1); acc=collections.defaultdict(list); worst=collections.defaultdict(list)
for s in range(6):
    g=G[:]; rnd.shuffle(g); a=set(g[:len(g)//2])
    for F in(a,set(g)-a):
        fit=[n for n in X if grp(n) in F]; te=[n for n in X if grp(n) not in F]
        for wb in(0.,.25,1.):
            h=place([C[n] for n in fit],wb); r={n:miss(X[n],h) for n in te}
            for k in('prose','other'):
                z=[n for n in te if kind(n)==k]; acc[wb,k].append((np.mean([T0[n] for n in z]),np.mean([r[n] for n in z])))
            for n in te: worst[wb,n].append(r[n]-T0[n])
            if s==0: acc[wb,'six'].append((np.mean([miss(v,H) for v in base.values()]),np.mean([miss(v,h) for v in base.values()])))
for k,v in acc.items(): v=np.array(v); d=v[:,1]-v[:,0]; print(f'weight of the six old texts {k[0]:.2f} | {k[1]:5} TEST halves {len(v)}: today {v[:,0].mean():.2f} -> {v[:,1].mean():.2f} RAM experts per word, change {d.min():+.2f} .. {d.max():+.2f}')
for wb in(0.,.25,1.):
    w=sorted((np.mean(v),n) for (b,n),v in worst.items() if b==wb); print(f'weight {wb}: texts worse on average {sum(x>0 for x,_ in w)} of {len(w)}; worst',' '.join(f'{n}{x:+.2f}' for x,n in w[-5:]),'| best',' '.join(f'{n}{x:+.2f}' for x,n in w[:4]),'| long',' '.join(f'{n}{x:+.2f}' for x,n in w if n.startswith('long')))
fl=C and np.array([sum(C.values())/len(C)][0]); out=[(fl[L,e],L,e) for L in range(40) for e in range(384) if not H[L,e]]; out.sort(reverse=True)
print('most used experts that lie in RAM today (uses per word, mean of the texts):',' '.join(f'L{L}/{e}:{x:.3f}' for x,L,e in out[:12]),'| the first 100 carry %.0f %%, 500 %.0f %% of all uses from RAM'%(100*sum(x[0] for x in out[:100])/sum(x[0] for x in out),100*sum(x[0] for x in out[:500])/sum(x[0] for x in out)))
