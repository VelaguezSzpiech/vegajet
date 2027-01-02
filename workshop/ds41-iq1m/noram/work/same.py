# every arm on identical tokens: loss and KL against the original, with paired differences and block errors
import numpy as np,os
from kl import vj,lsm,W,V,C,B
from concurrent.futures import ProcessPoolExecutor
D='out/q-ref1/'
def get(c,n,arm):
    i=C.index(c)*1024
    if arm=='original': q=vj(W+'w8_original_teacher/live/original.vjlg')[i:i+n]
    elif arm=='live': q=vj(W+'w17_quality_fixed/live/raw_m1_h128_w38/logits.vjlg')[i:i+n]
    else: q=np.memmap(D+f'{arm}@ref-{c}.f32',np.float32,'r').reshape(-1,V)[:n]
    o=vj(W+'w8_original_teacher/live/original.vjlg')[i:i+n]; t=np.array(B[c][1:n+1]); nll=[];kl=[];hit=[];sh=[]
    for s in range(0,n,64):
        Q=lsm(q[s:s+64]);L=lsm(o[s:s+64]); k=t[s:s+64]; m=min(len(k),len(Q)); nll.append(-Q[np.arange(m),k[:m]]); kl.append((np.exp(L)*(L-Q)).sum(-1)); hit.append(Q.argmax(-1)==L.argmax(-1))
    return c,n,arm,np.concatenate(nll),np.concatenate(kl),np.concatenate(hit)
def g(a): return get(*a)
if __name__=='__main__':
    J=[]
    for c,arms in (('code',['full','k83','giga']),('multi_turn_chat',['full'])):
        n=min(os.path.getsize(D+f'{a}@ref-{c}.f32')//4//V for a in arms); J+=[(c,n,a) for a in ['original','live']+arms]
    R={}
    with ProcessPoolExecutor(7) as ex:
        for c,n,a,*x in ex.map(g,J): R[c,a]=x; print(f'{c:16}{a:9} n={n} loss {x[0].mean():.4f} KL {x[1].mean():.4f} median {np.median(x[1]):.4f} top-1 {100*x[2].mean():.1f}% | KL by quarter',np.round([y.mean() for y in np.array_split(x[1],4)],3))
    se=lambda d:(lambda b:b.std(ddof=1)/len(b)**.5)(np.array([d[i:i+32].mean() for i in range(0,len(d),32)]))
    for c,a,b in (('code','full','live'),('code','k83','live'),('code','k83','full'),('code','giga','full'),('multi_turn_chat','full','live')):
        for i,n in ((0,'loss'),(1,'KL')): d=R[c,a][i]-R[c,b][i]; print(f'{c} {a} minus {b}: {n} {d.mean():+.4f} +-{se(d):.4f}')
