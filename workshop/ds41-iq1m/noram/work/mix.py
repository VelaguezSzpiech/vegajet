import re,collections,numpy as np,glob
from per import get
from kl import lsm,vj,W,V,C,B
from concurrent.futures import ProcessPoolExecutor
A=['full','fullb','p8','t03','t10','t30','k83']; D=['code','multi_turn_chat']
def fg(c,a): f=glob.glob(f'out/[NX]*/{a}@ref-{c}.f32'); return f[0] if f else None
def kf(x):
    c,a=x; f=fg(c,a)
    if not f: return x,None
    q=np.memmap(f,np.float32,'r').reshape(-1,V); r=np.memmap(fg(c,'full'),np.float32,'r').reshape(-1,V)
    o=vj(W+'w8_original_teacher/live/original.vjlg')[C.index(c)*1024:(C.index(c)+1)*1024]; t=np.array(B[c][1:1025]); n=[];k=[];s=[];ko=[]
    for i in range(0,1024,64):
        Q=lsm(q[i:i+64]);R=lsm(r[i:i+64]);O=lsm(o[i:i+64]);m=t[i:i+64]; n.append(-Q[np.arange(len(m)),m]);k.append((np.exp(R)*(R-Q)).sum(-1));s.append(R.argmax(-1)==Q.argmax(-1));ko.append((np.exp(O)*(O-Q)).sum(-1))
    return x,[np.concatenate(v) for v in (n,ko,k,s)]
if __name__=='__main__':
    with ProcessPoolExecutor(6) as ex: R=dict(ex.map(kf,[(c,a) for c in D for a in A]))
    T=collections.defaultdict(list)
    for f in glob.glob('cards/[NX]?.log'):
        for m in re.finditer(r'MEASURED step phase=(\w+)@ref-(\S+) pos=(\d+) rows=6 ms=(\S+) cold=(\d+) card_bytes=(\d+)',open(f,errors='replace').read()):
            if int(m[3])>=30: T[m[2],m[1]].append((float(m[4]),int(m[5]),int(m[6])/1e6))
    se=lambda d:(lambda b:b.std(ddof=1)/len(b)**.5)(np.array([d[i:i+32].mean() for i in range(0,len(d),32)]))
    for c in D:
        for a in A:
            if not R[c,a]: print(c,a,'not finished'); continue
            n,ko,k,s=R[c,a]; d=n-R[c,'full'][0]; e=ko-R[c,'full'][1]; x=np.array(T[c,a]).mean(0)
            print(f'{c:16}{a:6} loss {d.mean():+.4f}+-{se(d):.4f} | KL to original {ko.mean():.4f} change {e.mean():+.4f}+-{se(e):.4f} | KL to full {k.mean():.4f} same top {100*s.mean():.1f}% | step {x[0]:.1f} ms, {x[1]:.1f} from RAM, {x[2]:.0f} MB')
