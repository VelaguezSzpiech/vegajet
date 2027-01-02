"""Does more knowledge about the first draft word help the choice of rows? Loss of the estimate 'draft word j right', text left out.
extra = main directions of the draft's own state (xraw), of the target state one word earlier (h), found without the judged text."""
from pol import *
import struct
C0='/srv/dev/projects/ds41-iq1m/'
def cap_h(n):
    b=open(C0+f'iq1s/work/caps/{n}.cap','rb').read(); N,_=struct.unpack('<2I',b[:8]); o=8+4*N*2+4*N*3*512
    return np.frombuffer(b,'<f4',N*5120,o).reshape(N,5120)
def nrm(x): return x/np.sqrt((x*x).mean(-1,keepdims=True))
X={n:nrm(np.load(C0+f'accept/work/cache/{n}_xraw.npy')) for n in NM}; H={n:nrm(cap_h(n)[T[n]['a']-1]) for n in NM}
def ll(p,y): p=np.clip(p,1e-4,1-1e-4); return -(y*np.log(p)+(1-y)*np.log(1-p)).mean()
def auc(p,y): r=p.argsort().argsort(); n1=y.sum(); return (r[y].sum()-n1*(n1-1)/2)/(n1*(len(y)-n1))
for j in (0,1,2):
    out={}
    for n in NM:
        oth=[m for m in NM if m!=n]; m_=lambda q:reach(F[q,0][1])[:,j]
        def pc(D,k):
            Z=np.concatenate([D[m] for m in oth]); mu=Z.mean(0); _,V_=np.linalg.eigh(np.cov((Z-mu)[::2].T@np.eye(Z.shape[1],dtype=np.float32)) if 0 else ((Z-mu)@(Z-mu).T)); U=V_[:,-k:]; W=(Z-mu).T@U; W/=np.linalg.norm(W,axis=0); return lambda q:(D[q]-mu)@W
        Dx={q:X[q][:,j] for q in NM}; px=pc(Dx,24); ph=pc(H,24)
        for name,fs in (('now',lambda q:F[q,0][0][:,j,:3]),('+draft state',lambda q:np.c_[F[q,0][0][:,j,:3],px(q)]),('+target state',lambda q:np.c_[F[q,0][0][:,j,:3],ph(q)])):
            f=fit(np.concatenate([fs(m)[m_(m)] for m in oth]),np.concatenate([F[m,0][1][m_(m),j] for m in oth]).astype(float),l2=3e-2 if name!='now' else 1e-3)
            y=F[n,0][1][m_(n),j]; out.setdefault(name,[]).append((ll(f(fs(n)[m_(n)]),y),f(fs(n)[m_(n)]),y))
    for name,r in out.items(): print('word',j+1,'%-14s'%name,'loss %.4f'%np.mean([a for a,_,_ in r]),'AUC %.3f'%auc(np.concatenate([b for _,b,_ in r]),np.concatenate([c for _,_,c in r])),'prose loss %.4f'%np.mean([a for n,(a,_,_) in zip(NM,r) if n in PROSE]),flush=True)
