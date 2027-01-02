# exact greedy head: int8 screen (one scale per row) + BF16 rescoring, over the whole real output matrix
import gg,numpy as np
D=3072;V=120832;u=2.0**-24;rng=np.random.default_rng(7)
bf=lambda b:(b.copy().view(np.uint16).astype(np.uint32)<<16).view(np.float32)
on=gg.rows('output_norm.weight',0,1).copy().view(np.float32).ravel()
T=rng.integers(0,V,24);H=[];K=[]
for i,t in enumerate(T):   # h = rms(a*direction of row t + noise)*output_norm; a=0: flat, no preferred token
    w=bf(gg.rows('output.weight',int(t),1)).ravel();a=[0,0.05,0.1,0.15,0.2,0.3][i%6]
    x=a*w/np.linalg.norm(w)+np.sqrt(1-a*a)*(lambda z:z/np.linalg.norm(z))(rng.standard_normal(D));x*=np.sqrt(D);H.append((x*on).astype(np.float32));K.append(a)
H=np.array(H).T;K=np.array(K);hn=np.linalg.norm(H.astype(np.float64),axis=0)
s8=np.abs(H).max(0)/127;X8=np.rint(H/s8);dx=np.linalg.norm(H-X8*s8,axis=0)   # int8 activations for the dot4 form
full=[];lo={};hi={}
for k in ('i8','i8x8','i7','i6'): lo[k]=[];hi[k]=[]
for r in range(0,V,1024):
    w=bf(gg.rows('output.weight',r,min(1024,V-r))).reshape(-1,D);full.append(w@H);wn=np.linalg.norm(w,axis=1)
    for k,m in (('i8',127),('i7',63),('i6',31),('i8x8',127)):
        s=np.abs(w).max(1)/m;q=np.rint(w/s[:,None]);e=np.linalg.norm(w-q*s[:,None],axis=1)*1.0001
        if k=='i8x8': a=(<email>(np.float32))*s[:,None]*s8;E=e[:,None]*hn+np.linalg.norm(q,axis=1)[:,None]*s[:,None]*dx
        else: a=(q@H)*s[:,None];E=e[:,None]*hn
        E=E+4*D*u*wn[:,None]*hn;lo[k].append(a-E);hi[k].append(a+E)
full=np.concatenate(full);best=full.argmax(0);top=np.sort(full,0)[-2:]
print('|h| %.1f'%hn.mean())
for k in lo:
    L=np.concatenate(lo[k]);U=np.concatenate(hi[k]);viol=int(((full<L)|(full>U)).sum());C=U>=L.max(0);n=C.sum(0)
    # the split over three cards with a threshold per card
    n3=sum((U[a:b]>=L[a:b].max(0)).sum(0) for a,b in ((0,40320),(40320,80640),(80640,V)))
    print(k,'bound violations',viol,'of',full.size,'| best token kept',int(C[best,np.arange(24)].sum()),'of 24 | candidates by a:',{float(a):(int(np.median(n[K==a])),int(n[K==a].max())) for a in np.unique(K)},'| three cards sum max',n3.max())
print('gap top1-top2 by a',{float(a):round(float((top[1]-top[0])[K==a].mean()),2) for a in np.unique(K)},'top logit',{float(a):round(float(top[1][K==a].mean()),1) for a in np.unique(K)})
