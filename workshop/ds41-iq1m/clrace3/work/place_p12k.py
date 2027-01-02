"""place_p12k.py: placement simulation with the recorded routes of the 12K prose text (cards/routes_p12k.log, FLOWL lines). SIMULATED counts; LRU of the engine, 236 slots.
A: today's file on this text, against the MEASURED 3.39 RAM experts per word. B: swaps fitted on halves of the OTHER texts, p12k never in the fit. C: p12k's first half in the fit too, its second half as test."""
import re
q=open('place_half.py').read(); exec(q[:q.index("T0={n:")]); q=open('place_half2.py').read(); exec(q[q.index('def swaps'):q.index('rnd=random')])
R={}
for l in open(sys.argv[1] if len(sys.argv)>1 else 'cards/routes_p12k.log'):
    m=re.match(r'FLOWL (\d+) r(\d+) n(\d+) p(\d+)((?: \d+:\S+){6})',l)
    if m: L,r,n,p=map(int,m.groups()[:4]); R.setdefault((p+r,n==1),{}).setdefault(L,[int(x.split(':')[0]) for x in m[5].split()])
ps=sorted({p for p,_ in R}); print('positions',ps[0],'to',ps[-1],len(ps))
def rows(sel): return np.array([[sel[p][L] for L in range(40)] for p in sorted(sel) if len(sel[p])==40])
read=rows({p:v for (p,one),v in R.items() if p<12480 and not one}); wr=rows({p:v for (p,one),v in R.items() if p>=12480 and one}); print('read words',len(read),'written words',len(wr))
def warm(h,first,rest,slots=236):
    c=collections.OrderedDict(); m=0
    for i,v in enumerate((first,rest)):
        for p in range(len(v)):
            for L in range(40):
                for e in v[p,L]:
                    if h[L,e]: continue
                    k=(L,e)
                    if k in c: c.move_to_end(k); continue
                    m+=i; c[k]=1
                    if len(c)>slots: c.popitem(False)
    return m/len(rest)
t0=warm(H,read,wr); u=lambda h,v: np.mean([[~h[L][v[p,L]] for L in range(40)] for p in range(len(v))])*240
print(f'A today: {t0:.2f} RAM experts per word simulated (MEASURED 3.39 on this text); uses from outside the cards {u(H,wr):.1f} per word; at 186/136/36 slots',' '.join(f'{warm(H,read,wr,z):.2f}' for z in(186,136,36)),flush=True)
L_=[n for n in X if n.startswith('long')]; T0={n:miss(v,H) for n,v in X.items()}; G=sorted({grp(n) for n in X}); rnd=random.Random(1)
A=collections.defaultdict(list); mid=len(wr)//2; Cp=cnt(np.concatenate([read,wr[:mid]]))/(len(read)+mid); t1=warm(H,np.concatenate([read,wr[:mid]]),wr[mid:])
for sp in range(4):
    g=G[:]; rnd.shuffle(g); a=set(g[:len(g)//2])
    for F in(a,set(g)-a):
        fit=[C[n] for n in X if grp(n) in F]
        for N in(100,300,1000):
            h,_=swaps(fit,N); A['B',N].append(warm(h,read,wr)-t0)
            h,_=swaps(fit+[Cp]*max(1,len(fit)//4),N); A['C',N].append(warm(h,np.concatenate([read,wr[:mid]]),wr[mid:])-t1)
            for n in X:
                if grp(n) not in F: A['Cl' if n in L_ else 'Cs',N].append(miss(X[n],h)-T0[n])
            A['C6',N].append(np.mean([miss(v,h)-miss(v,H) for v in base.values()]))
for N in(100,300,1000):
    z=lambda k:f'{np.mean(A[k,N]):+.2f} ({min(A[k,N]):+.2f} .. {max(A[k,N]):+.2f})'
    print(f'{N} swaps | B p12k, never fitted: {z("B")} from {t0:.2f} | C second half of p12k, first half fitted: {z("C")} from {t1:.2f}; there other test texts short {z("Cs")}, long {z("Cl")}, old six {z("C6")}',flush=True)
