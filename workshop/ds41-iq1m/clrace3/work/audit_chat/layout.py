"""layout.py LOG: verdict of the layout run again from the LAYOUT ROWS lines, without clctx's code. Weights: length of layer 39 squared (the only lengths in the log), so pooled values are approximate."""
import re,sys,math,random
t=open(sys.argv[1],errors='replace').read(); K=('one word','three words','tiles, normal math','tiles, 8-bit bundle')
R={}; P={}; O={}
for l in t.split('\n'):
    for k in K:
        m=re.match(r'LAYOUT ROWS (\w+) '+re.escape(k)+r'((?: [\d.e+-]+)+)$',l)
        if m: R[m[1],k]=[float(x) for x in m[2].split()]
        m=re.match(r'MEASURED LAYOUT (\w+) '+re.escape(k)+r' against six: relL2 ([\d.]+) \(layers ([\d. ]+)\).*before/after ([\d.]+)/([\d.]+), neighbour layer ([\d.]+)/([\d.]+)',l)
        if m: P[m[1],k]=float(m[2]); O[m[1],k]=[float(m[i]) for i in range(4,8)]
L={a:[float(x.split(':')[1]) for x in s.split()] for a,s in re.findall(r'LAYOUT WORDS (\w+) last rows word:length of layer 39 (.*)',t)}
T=sorted({a for a,_ in R}); assert all(len(R[a,k])==128==len(L[a]) for a in T for k in K)
def pool(k,idx):
    z=n=0.
    for a in T:
        for i in idx[a]: w=L[a][i]**2; z+=w*R[a,k][i]**2; n+=w
    return math.sqrt(z/n)
A={a:range(128) for a in T}
def v(f):
    far=max(f[0],f[1]); return 'FAULT' if f[2]>1.5*far else 'ORDINARY' if f[2]<=far else 'UNDECIDED'
for a in T:
    f=[pool(k,{b:(range(128) if b==a else []) for b in T}) for k in K]; print(a,'recalculated',[f'{x:.4f}' for x in f],'printed',[P[a,k] for k in K],'alone:',v(f),'| by the printed values:',v([P[a,k] for k in K]),'| own nearer than every neighbour:',all(P[a,k]<min(O[a,k]) for k in K))
f=[pool(k,A) for k in K]; print('both recalculated',[f'{x:.4f}' for x in f],v(f),'| bundle judged like the tiles:',v([f[0],f[1],f[3]]),'%.2f'%(f[3]/max(f[:2])))
print('every row the same weight',[f"{math.sqrt(sum(R[a,k][i]**2 for a in T for i in range(128))/(128*len(T))):.4f}" for k in K])
random.seed(1); c={}; d={}
for _ in range(4000):
    idx={a:[random.randrange(128) for _ in range(128)] for a in T}; g=[pool(k,idx) for k in K]; x=v(g); c[x]=c.get(x,0)+1; x=v([g[0],g[1],g[3]]); d[x]=d.get(x,0)+1
print('rows drawn again 4000 times: tiles',c,'| bundle',d)
for n,h in (('bundle (chat 1)',[37,12,13,15,3,4]),('six words (chat 3)',[28,20,10,15,7,1])):
    N=sum(h); m=sum((i+1)*x for i,x in enumerate(h))/N; s=math.sqrt(sum(x*(i+1-m)**2 for i,x in enumerate(h))/(N-1)/N); print(f'accepted words per step {n}: {m:.3f} +- {s:.3f} ({N} steps)')
