"""follow.py : resident experts that FOLLOW THE TEXT: after the words read so far, swap N cold experts used there for resident ones not used there. Judged only on later words. SIMULATED, LRU 236 slots,
same number per layer, no placement file. p12k: fit on the 192 words before, test on 191 written. Long recorded texts: fit on the first half, test on the second."""
exec(open('placeb.py').read().split("M=trace(H)")[0]); import numpy as np
def warm2(h,a,b,slots=236):          # as warm(), RAM experts per word of b
    return warm(h,a,b,slots)
def follow(v,N):
    c=np.zeros((40,384))
    for p in range(len(v)):
        for L in range(40): c[L,v[p,L]]+=1
    h=H.copy(); P=[]
    for L in range(40):
        cold=sorted((e for e in range(384) if not H[L,e] and c[L,e]),key=lambda e:-c[L,e]); res=sorted((e for e in range(384) if H[L,e]),key=lambda e:(c[L,e],e))
        P+=[(c[L,a]-c[L,b],L,a,b) for a,b in zip(cold,res) if c[L,a]>c[L,b]]
    P.sort(key=lambda x:-x[0])
    for _,L,a,b in P[:N]: h[L,a]=True; h[L,b]=False
    return h,min(N,len(P))
def show(name,a,b):
    t=warm2(H,a,b); o=[]
    for N in(100,300,1000,9999):
        h,k=follow(a,N); o.append(f'{k} swaps {warm2(h,a,b):.2f}')
    print(f'{name}: fit {len(a)} words, test {len(b)}: today {t:.2f} | '+' | '.join(o),flush=True)
if __name__=='__main__':
    show('p12k',read,wr)
    for q in(48,96): show(f'p12k, only the last {q} words read',read[-q:],wr)
    for nme,v in X.items():
        if len(v)>=300: show(nme,v[:len(v)//2],v[len(v)//2:])
