# KL against the original model on the 4,096 sealed tokens: IQ1_S arms and the live pruned engine
import numpy as np,glob,sys
W='/srv/dev-bulk/vj-ds41-swarm/math_engine_workers/'; V=129280; C=['code','prose','multi_turn_chat','technical']
from concurrent.futures import ProcessPoolExecutor
vj=lambda p:np.memmap(p,np.float32,'r',offset=16,shape=(4096,V))
import json; B={b['category']:b['ids'] for b in json.load(open(W+'w8_original_teacher/tokens.json'))['blocks']}
def lsm(x): x=np.asarray(x,np.float64); x=x-x.max(-1,keepdims=True); return x-np.log(np.exp(x).sum(-1,keepdims=True))
def one(a):
    arm,c=a; ci=C.index(c); o=vj(W+'w8_original_teacher/live/original.vjlg')[ci*1024:(ci+1)*1024]
    if arm=='original': q=o
    elif arm=='live pruned engine': q=vj(W+'w17_quality_fixed/live/raw_m1_h128_w38/logits.vjlg')[ci*1024:(ci+1)*1024]
    else:
        f=[p for p in glob.glob(f'out/q-ref*/{arm}@ref-{c}.f32')]
        if not f: return arm,c,None
        q=np.fromfile(f[-1],np.float32).reshape(-1,V)
    n=len(q); kl=[];hit=[];nll=[]
    for s in range(0,n,64):
        L=lsm(o[s:min(n,s+64)]); Q=lsm(q[s:s+64]); kl.append((np.exp(L)*(L-Q)).sum(-1)); hit.append(L.argmax(-1)==Q.argmax(-1)); t=np.array(B[c][s+1:s+1+len(L)]); nll.append(-Q[np.arange(len(L)),t])
    return arm,c,(np.concatenate(kl),np.concatenate(hit),np.concatenate(nll))
if __name__=='__main__':
    arms=['original','live pruned engine','giga','k83','full']; R={}
    with ProcessPoolExecutor(6) as ex:
        for a,c,r in ex.map(one,[(a,c) for a in arms for c in C]): R[a,c]=r
    for a in arms:
        g=[R[a,c] for c in C if R[a,c]]
        if not g: print(a,'no data'); continue
        k,h,n=(np.concatenate([x[i] for x in g]) for i in range(3)); bl=[k[i:i+64].mean() for i in range(0,len(k),64)]
        print(f'{a:20} n={len(k)} KL {k.mean():.4f} (+-{np.std(bl)/np.sqrt(len(bl)):.4f}) median {np.median(k):.4f} top-1 {100*h.mean():.1f}% loss {n.mean():.4f} |',' '.join(f'{c}: {R[a,c][0].mean():.3f}/{100*R[a,c][1].mean():.1f}%' for c in C if R[a,c]))
