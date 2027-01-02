# RAM experts per word against the bytes for experts on the cards. SIMULATED on recorded routes (loader of clrace3/work/place_half.py, read only).
import os; os.chdir('/srv/dev/projects/ds41-iq1m/clrace3/work'); s=open('place_half.py').read(); exec(s[:s.index("T0={n:")])
siz=np.zeros(40)
for l in open(R+'dsdense/work/qual6/place/S315_draft240GiB.place'): a=l.split(); siz[int(a[0])]=int(a[2])
H2=hot(R+'iq1s/work/place/S302.place'); Al=dict(base); Al.update(X)
b=lambda h:(h.sum(1)*siz).sum()/3/1e6
f=sum(C.values())/len(C)+sum(B)/len(B) # heat over all texts: which experts go first or come back first
def move(h,mb): # mb per card more (+) or less (-) for experts, by heat per byte; optimistic, because the heat comes from the same texts
    h=h.copy(); keys=[(f[l,e]/siz[l],l,e) for l in range(40) for e in range(384) if h[l,e]==(mb<0)]; keys.sort(reverse=mb>0); left=abs(mb)*3e6
    for _,l,e in keys:
        if left<siz[l]: break
        h[l,e]=mb>0; left-=siz[l]
    return h
def line(name,h,slots):
    v={n:miss(x,h,slots) for n,x in Al.items()}; L=[v[n] for n in v if n.startswith('long')]; print(f'{name}: {h.sum()} experts, {b(h):.0f} MB per card, slots {slots}: RAM experts per word mean {np.mean(list(v.values())):.2f}, median {np.median(list(v.values())):.2f}, worst {max(v.values()):.2f}, long texts {np.mean(L):.2f}',flush=True)
print(len(Al),'texts, expert bytes per card and layer',sorted(set((siz/3e6).round(3))))

slot=163676160/36/1e6
for n,h in(('S302 (no draft)',H2),('draft file',H)):
    for sl in(36,61,86,136,186,236): line(f'{n}, slots paid with resident experts',move(h,-(sl-36)*slot) if sl>36 else h,sl)
