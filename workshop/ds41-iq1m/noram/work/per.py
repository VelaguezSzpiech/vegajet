# per text: each arm against the original and against the live engine, blocks of 32 tokens for the error
import numpy as np,glob,sys
from kl import vj,lsm,W,V,C,B
from concurrent.futures import ProcessPoolExecutor
def get(a):
    c,arm=a; i=C.index(c)*1024; o=vj(W+'w8_original_teacher/live/original.vjlg')[i:i+1024]
    if arm=='original': q=o
    elif arm=='live': q=vj(W+'w17_quality_fixed/live/raw_m1_h128_w38/logits.vjlg')[i:i+1024]
    else:
        f=glob.glob(f'out/N*/{arm}@ref-{c}.f32')
        if not f: return a,None
        q=np.memmap(f[0],np.float32,'r').reshape(-1,V)
    t=np.array(B[c][1:1025]); n=[];k=[];h=[]
    for s in range(0,1024,64):
        Q=lsm(q[s:s+64]);L=lsm(o[s:s+64]);m=t[s:s+64]; n.append(-Q[np.arange(len(m)),m]);k.append((np.exp(L)*(L-Q)).sum(-1));h.append(Q.argmax(-1)==L.argmax(-1))
    return a,[np.concatenate(x) for x in (n,k,h)]
if __name__=='__main__':
    A=sys.argv[1].split(',') if len(sys.argv)>1 else ['original','live','full','fullb','k83']
    with ProcessPoolExecutor(5) as ex: R=dict(ex.map(get,[(c,a) for c in C for a in A]))
    for c in C:
        for a in A:
            if R[c,a]: n,k,h=R[c,a]; print(f'{c:16}{a:9} loss {n.mean():.4f} KL {k.mean():.4f} median {np.median(k):.4f} top-1 {100*h.mean():.1f}%')
    def se(x): b=np.array([x[i:i+32].mean() for i in range(0,len(x),32)]); return b.std(ddof=1)/len(b)**.5
    for a,b in [('fullb','full'),('k83','full'),('full','live'),('k83','live')]:
        for i,n in ((0,'loss'),(1,'KL')):
            D=[(c,R[c,a][i]-R[c,b][i]) for c in C if R.get((c,a)) and R.get((c,b))]
            if D: print(f'{a} minus {b} {n:5}',' '.join(f'{c}: {d.mean():+.4f}+-{se(d):.4f}' for c,d in D),f'| without chat {np.concatenate([d for c,d in D if c!="multi_turn_chat"]).mean():+.4f}+-{se(np.concatenate([d for c,d in D if c!="multi_turn_chat"])):.4f}')
