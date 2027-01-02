"""survey.py FILE...   One row against six from the same state (files of VJ_SPEC_SURVEY). For every pair the compressor completed: codes of both kernels,
the exact codes in double precision from each kernel's own inputs, and how close the flipped values are to the rounding boundary."""
import sys,struct,numpy as np,collections
B=np.array([.25,.75,1.25,1.75,2.5,3.5,5.0]); D=np.array([0,.5,1,1.5,2,3,4,6])
def e4m3(b): e,m=(b>>3)&15,b&7; return np.where(e==0,m*2.**-9,(1+m/8)*2.**(e-7.))
TAB=e4m3(np.arange(127))
def enc(x): # nearest E4M3, ties to even code
    i=np.searchsorted(TAB,x); i=np.clip(i,1,126); lo,hi=TAB[i-1],TAB[i]; up=(x-lo>hi-x)|((x-lo==hi-x)&(i%2==0)); return np.where(up,i,i-1)
def exact(val,gate,norm,freq,pos):
    v=val.astype(float).reshape(2,512); g=gate.astype(float).reshape(2,512); w=np.exp(g-g.max(0)); x=(w*v).sum(0)/w.sum(0)
    x=x/np.sqrt((x*x).mean()+1e-20)*norm; a=(pos-1)*freq.astype(float); t=x[448:].reshape(32,2).copy()
    x[448::2]=t[:,0]*np.cos(a)-t[:,1]*np.sin(a); x[449::2]=t[:,0]*np.sin(a)+t[:,1]*np.cos(a)
    b=np.maximum(np.abs(x).reshape(32,16).max(1),6*2.**-9); sc=enc(b/6); return x,sc,x/np.repeat(TAB[sc],16),b/6
def codes(q): c=np.searchsorted(B,np.minimum(np.abs(q),6)); return np.where((q<0)&(c>0),c|8,c)
def nib(s): r=np.empty(512,int); r[::2]=s[:256]&15; r[1::2]=s[:256]>>4; return r
def read(f):
    d=open(f,'rb').read(); assert d[:8]==b'SURVEY  '; o=8; R={}
    while o<len(d):
        m,pos,l,kind,c,P=struct.unpack_from('<6I',d,o); assert m==0x59565253; o+=24
        win=np.frombuffer(d,np.uint8,528,o); o+=528; ex={}
        for _ in range(6): i,w=struct.unpack_from('<If',d,o); ex[i]=w; o+=8
        cmp_=None
        if c: a=np.frombuffer(d,np.float32,2048+512+32,o); o+=4*2592; cmp_=(a[:1024],a[1024:2048],a[2048:2560],a[2560:2592],np.frombuffer(d,np.uint8,288,o)); o+=288
        R[pos,l,kind]=(win,ex,cmp_,P)
    return R
sg=lambda b:np.where(b&128,-(b&127).astype(int),(b&127).astype(int))
tot=collections.Counter()
for f in sys.argv[1:]:
    R=read(f); name=f.rsplit('.',1)[1]; pos=sorted({k[0] for k in R}); print(f'== {name}: {len(pos)} positions')
    rel={}
    try:
        for l in open('cards/survey1.log',errors='replace'):
            if l.startswith('SURVEY '+name+' '): t=dict(x.split('=') for x in l.split()[2:] if '=' in x and x[0]!='b'); rel[int(t['pos'])]=float(t['relL2'])
    except OSError: pass
    for p in pos:
        first=None; cf=[]; ndiff=0; exl=[]
        for l in range(40):
            a,b=R[p,l,0],R[p,l,1]; dw=np.abs(sg(a[0][:512])-sg(b[0][:512])); sc=(a[0][512:]!=b[0][512:]).any()
            if dw.any() or sc:
                ndiff+=1
                if first is None: first=(l,int((dw>0).sum()),int(dw.max()),bool(sc))
            if set(a[1])!=set(b[1]):
                gone=[(i,a[1][i]) for i in a[1] if i not in b[1]]; new=[(i,b[1][i]) for i in b[1] if i not in a[1]]; exl.append((l,gone,new))
            if a[2] is not None:
                tot['pairs']+=1; X=[exact(*c[2][:4],p) for c in (a,b)]; N=[nib(c[2][4]) for c in (a,b)]; S=[c[2][4][256:].astype(int) for c in (a,b)]
                tot['codes']+=512
                for x,n,s,w in zip(X,N,S,('one','six')): tot['wrong_'+w]+=int((codes(x[2])!=n).sum()); tot['wrongscale_'+w]+=int((x[1]!=s).sum())
                inp=max(np.linalg.norm(a[2][j].astype(float)-b[2][j])/np.linalg.norm(a[2][j].astype(float)) for j in (0,1))
                fl=np.nonzero(N[0]!=N[1])[0]; sf=np.nonzero(S[0]!=S[1])[0]
                if len(fl) or len(sf):
                    q0,q1=X[0][2],X[1][2]; cf.append((l,inp,[(int(i),float(q0[i]),float(q1[i]),float(np.abs(B-abs(q0[i])).min()),int(N[0][i]),int(N[1][i])) for i in fl[:4]],len(fl),[(int(i),float(X[0][3][i]),float(X[1][3][i])) for i in sf]))
        r=rel.get(p,0); 
        tot['positions']+=1; tot['cmp_flip_positions']+=bool(cf); tot['jump']+=r>1e-3; tot['jump_with_cmp_flip']+=r>1e-3 and bool(cf); tot['expert_positions']+=bool(exl); tot['jump_with_expert']+=r>1e-3 and bool(exl); tot['jump_neither']+=r>1e-3 and not cf and not exl
        if r>1e-3 or cf or exl:
            print(f'pos {p} relL2 {r:.1e} layers with other window {ndiff}, first (layer, values, step, scale) {first}')
            for l,i,x,n,s in cf: print(f'    compressor layer {l}: inputs relL2 {i:.1e}, {n} codes flipped, index one-row six-row distance codes: '+'; '.join('%d %.8f %.8f %.1e %d>%d'%t for t in x)+(f' | scales {s}' if s else ''))
            for l,g,n in exl[:2]: print(f'    experts layer {l}: one row {g} six rows {n}')
print(dict(tot))
