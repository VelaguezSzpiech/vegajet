"""place_half2.py: three checks on place_half.py. SIMULATED. (1) how much of the RAM experts of the 64-word texts is the cold cache: the same count on the first 64 words of long texts.
(2) English prose alone. (3) only the N best swaps instead of a new file (fit half, all texts and the six old ones weighted 1)."""
s=open('place_half.py').read(); exec(s[:s.index("T0={n:")])
T0={n:miss(v,H) for n,v in X.items()}; L=[n for n in X if n.startswith('long')]
print('(1) today, RAM experts per word: first 64 words / whole text:',' '.join(f'{n}:{miss(X[n][:64],H):.2f}/{T0[n]:.2f}' for n in L),'| old six',' '.join(f'{n}:{miss(v[:64],H):.2f}/{miss(v,H):.2f}' for n,v in base.items()),flush=True)
G=sorted({grp(n) for n in X}); EN=[n for n in X if n in('prose_en_storm','ref-prose')or n.startswith('en_')]
def swaps(cs,N):
    f=sum(cs)/len(cs)+sum(B)/len(B); c=[]
    for l in range(40):
        i=[e for e in range(384) if H[l,e]]; o=[e for e in range(384) if not H[l,e]]; i.sort(key=lambda e:f[l,e]); o.sort(key=lambda e:-f[l,e])
        c+=[(f[l,b]-f[l,a],l,a,b) for a,b in zip(i,o) if f[l,b]>f[l,a]]
    c.sort(reverse=True); h=H.copy()
    for _,l,a,b in c[:N]: h[l,a]=False; h[l,b]=True
    return h,min(N,len(c))
rnd=random.Random(1); A=collections.defaultdict(list)
for sp in range(4):
    g=G[:]; rnd.shuffle(g); a=set(g[:len(g)//2])
    for F in(a,set(g)-a):
        for N in(100,300,1000,9999):
            h,k=swaps([C[n] for n in X if grp(n) in F],N)
            for n in X:
                if grp(n) in F: continue
                d=miss(X[n],h)-T0[n]; A[N,'long' if n in L else 'short prose' if 'prose' in n else 'short other'].append(d)
                if n in EN: A[N,'short English'].append(d)
            A[N,'old six'].append(np.mean([miss(v,h)-miss(v,H) for v in base.values()])); A[N,'swaps'].append(k)
for N in(100,300,1000,9999): print('(3) at most',N,'swaps (made %.0f):'%np.mean(A[N,'swaps']),' | '.join(f"{k} {np.mean(A[N,k]):+.2f} (worst {max(A[N,k]):+.2f})" for k in('short prose','short English','short other','long','old six')),flush=True)
