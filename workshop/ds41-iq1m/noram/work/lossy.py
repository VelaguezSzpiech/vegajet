# Six-row quality arms: KL and loss against the original model, loss against unpruned IQ1_S, step time
import re,glob,sys,os,collections,numpy as np
from concurrent.futures import ProcessPoolExecutor
from kl import vj,lsm,W,V,C,B
PAT=sys.argv[1] if len(sys.argv)>1 else 'out/[NX]*'
def one(a):
    f,arm,c=a; o=vj(W+'w8_original_teacher/live/original.vjlg')[C.index(c)*1024:(C.index(c)+1)*1024]
    q=np.memmap(f,np.float32,'r').reshape(-1,V); r=np.memmap(os.path.dirname(f)+'/../'+REF[c],np.float32,'r').reshape(-1,V) if c in REF else None
    kl=[];hit=[];nll=[];same=[]
    for s in range(0,1024,64):
        L=lsm(o[s:s+64]); Q=lsm(q[s:s+64]); kl.append((np.exp(L)*(L-Q)).sum(-1)); hit.append(L.argmax(-1)==Q.argmax(-1))
        t=np.array(B[c][s+1:s+65]); nll.append(-Q[np.arange(len(t)),t])
        if r is not None: same.append(r[s:s+64].argmax(-1)==Q.argmax(-1))
    return arm,c,[np.concatenate(x) if x else None for x in (kl,hit,nll,same)]
J=[]; REF={}
for f in sorted(glob.glob(PAT+'/*@ref-*.f32')):
    a,c=re.match(r'(.*)@ref-(.*)\.f32',os.path.basename(f)).groups(); J.append((f,a,c))
    if a=='full': REF[c]=os.path.relpath(f,os.path.dirname(f)+'/..')
if __name__=='__main__':
    R=collections.defaultdict(dict)
    with ProcessPoolExecutor(6) as ex:
        for a,c,r in ex.map(one,J): R[a][c]=r
    for a in sorted(R,key=lambda a:(a!='full',a)):
        cs=[c for c in C if c in R[a]]; full=[c for c in cs if c in R['full']]
        cat=lambda i:np.concatenate([R[a][c][i] for c in cs])
        d=np.concatenate([R[a][c][2]-R['full'][c][2] for c in full]) if full else np.zeros(1); b=np.array([d[i:i+64].mean() for i in range(0,len(d),64)])
        s=np.concatenate([R[a][c][3] for c in full]) if full else np.zeros(1)
        print(f'{a:14} n={len(cat(0))} KL to original {cat(0).mean():.4f} top-1 {100*cat(1).mean():.1f}% | loss {cat(2).mean():.4f}, against full {d.mean():+.4f} +-{b.std()/max(1,len(b)-1)**.5:.4f}, same top token {100*s.mean():.1f}% |',' '.join(f'{c}: {(R[a][c][2]-R["full"][c][2]).mean():+.4f}' for c in full))
    T=collections.defaultdict(list)
    for f in glob.glob('cards/[NX]*.log'):
        for m in re.finditer(r'MEASURED step phase=(\S+)@(\S+) pos=(\d+) rows=6 ms=(\S+) cold=(\d+) card_bytes=(\d+)',open(f,errors='replace').read()):
            if int(m[3])>=30: T[m[1]].append((float(m[4]),int(m[5]),int(m[6])/1e6))
    for a,v in sorted(T.items()): x=np.array(v); print(f'{a:14} six-row step median {np.median(x[:,0]):.1f} mean {x[:,0].mean():.1f} ms, {x[:,1].mean():.1f} experts from RAM, {x[:,2].mean():.1f} MB per card')
