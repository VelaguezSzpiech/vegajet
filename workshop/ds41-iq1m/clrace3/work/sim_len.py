"""Length rule fitted on half of the recorded texts, tested on the other half. SIMULATED: real loop (sim_len.cpp), 150 tokens, step times of adapt2.
The 20 held-out texts have no recorded drafts; this uses the 16 recorded texts (12 prompts; a text and its thinking twin stay in one half)."""
import struct,subprocess,itertools,random,sys,numpy as np
DR=sys.argv[1] if len(sys.argv)>1 else '2470'
T={}; f=open('sim_texts.bin','rb'); n,=struct.unpack('i',f.read(4))
for _ in range(n):
    nm=f.read(16).split(b'\0')[0].decode(); a,b=struct.unpack('2i',f.read(8)); g=lambda k,t:np.frombuffer(f.read(4*k),t)
    ids,A,d,c,m=g(a,'i4'),g(b,'i4'),g(5*b,'i4').reshape(b,5),g(5*b,'f4').reshape(b,5),g(5*b,'f4').reshape(b,5); T[nm]=(ids,A,d,c,m)
names=list(T); ENG=(-0.7399,0.7782,0.5061)
def fit(tx):
    X=[];Y=[]
    for t in tx:
        ids,A,d,c,m=T[t]
        for i,p in enumerate(A):
            for j in range(5):
                if p+1+j>=len(ids): break
                q=min(max(c[i,j],1e-4),1-1e-4); X.append((1,np.log(q/(1-q)),min(max(m[i,j],0),40))); ok=d[i,j]==ids[p+1+j]; Y.append(ok)
                if not ok: break
    X=np.array(X);Y=np.array(Y,float); w=np.zeros(3)
    for _ in range(30):
        p=1/(1+np.exp(-X@w)); w-=np.linalg.solve((X.T*(p*(1-p)))@X+1e-3*np.eye(3),X.T@(p-Y)+1e-3*w)
    return tuple(w)
def sim(rows,seeds,tab=False):
    P=subprocess.run(['./sim_len',DR,str(seeds)]+(['t'] if tab else []),input='\n'.join(' '.join(map(str,r)) for r in rows)+'\n',capture_output=True,text=True,check=True).stdout.split('\n')
    out=np.array([[[float(z) for z in x.split(':')[1:3]] for x in l.split()] for l in P if l.strip()]); return out[...,0]/out[...,1]/1000 # ms per token [rule,text]
grp=lambda t:t.rstrip('t') if t[-1]=='t' else t
G=sorted({grp(t) for t in names}); pg=[g for g in G if g[0]=='p']; cg=[g for g in G if g[0]=='c']
ix=lambda gs:[i for i,t in enumerate(names) if grp(t) in gs]
K=lambda x:1000/x
grid=list(itertools.product((.5,.7,.85,1,1.2,1.5,2),(.8,.9,1,1.1,1.25,1.5),(0,.5,1,1.5),(2,3,4,5)))
gi=[ENG+g for g in grid]; base=gi.index(ENG+(1,1,1,5)); plain=sim([ENG+(1,1,1,0)],16)[0]
E=sim(gi,16)
lim=[(a,b,c,int(100*d)) for a,b,c,d in itertools.product((.3,.4,.5,.6,.7),(.2,.3,.4,.5,.6,.7),(.2,.3,.4,.5,.6,.7),(.2,.3,.4,.5,.6,.7)) ]
TB=sim([ENG+l for l in lim],16,True)
splits=[]
for a in itertools.combinations(pg,3):
    for b in itertools.combinations(cg,3): splits.append((set(a)|set(b)))
first={'prose1','prose3','prose5','code1','code3','code5'}
rnd=random.Random(1); use=[first,set(G)-first]+rnd.sample(splits,60)
res={k:[] for k in('refit','edges','both','table')}
for si,F in enumerate(use):
    fi,te=ix(F),ix(set(G)-F); w=fit([names[i] for i in fi]); R=sim([w+g for g in grid],16)
    pick={'refit':(R,base),'edges':(E,E[:,fi].mean(1).argmin()),'both':(R,R[:,fi].mean(1).argmin()),'table':(TB,TB[:,fi].mean(1).argmin())}
    pr=[i for i in te if names[i][0]=='p']
    for k,(M,j) in pick.items():
        res[k].append([K(M[j,te].mean())-K(E[base,te].mean()),K(M[j,pr].mean())-K(E[base,pr].mean()),K(M[j,fi].mean())-K(E[base,fi].mean())])
        if si<2: print(f'split {si+1} {k:6} fit {K(M[j,fi].mean()):6.1f} (today {K(E[base,fi].mean()):6.1f}) | TEST {K(M[j,te].mean()):6.1f} (today {K(E[base,te].mean()):6.1f}, plain {K(plain[te].mean()):.1f}) {res[k][-1][0]:+.2f} | TEST prose {K(M[j,pr].mean()):6.1f} (today {K(E[base,pr].mean()):6.1f}) {res[k][-1][1]:+.2f} | rule {lim[j] if k=="table" else grid[j]} w {np.round(w,3) if k in("refit","both") else "engine"}')
print(f'draft {DR} us; 62 splits, tok/s against today: mean [5 % .. 95 %]')
for k,v in res.items():
    v=np.array(v); print(f'  {k:6} test {v[:,0].mean():+.2f} [{np.percentile(v[:,0],5):+.2f} .. {np.percentile(v[:,0],95):+.2f}]  test prose {v[:,1].mean():+.2f} [{np.percentile(v[:,1],5):+.2f} .. {np.percentile(v[:,1],95):+.2f}]  on the fitted half {v[:,2].mean():+.2f}')
print('fixed settings, all texts: prose / code tok/s'); P=[i for i,t in enumerate(names) if t[0]=='p']; C=[i for i,t in enumerate(names) if t[0]=='c']
for g in((1,1,1,1),(1,1,1,2),(1,1,1,3),(1,1,1,4),(1,1,1,5)): x=sim([ENG+g],64)[0]; print('  at most',g[3],'draft words',round(K(x[P].mean()),1),round(K(x[C].mean()),1))
