"""bins_study.py SEED GOLD: open tiles of the first screen and tiles of the last choice, per layer, for bins as today, signed bins, two-term query. Real seed keys (1 % jitter against ties), golden query. ESTIMATE."""
import struct, sys, numpy as np
raw=np.memmap(sys.argv[1],np.uint8,"r"); nl,T,ring=struct.unpack_from('<3I',raw,8); SP=(0,1,5,9,13,17,21,25,29,33,37,41); o=24; D={}
for l in range(nl):
    if l in SP:
        o+=T*4608; D[l]=np.frombuffer(raw,np.float32,T*128,o).reshape(T,128); o+=T*512+T*144
    else: o+=ring*1152
g=np.load(sys.argv[2]); NM=np.sqrt(128)*1.001; K=1024
def cutbin(b): h=np.bincount(b,minlength=K); c=np.cumsum(h[::-1]); i=np.argmax(c>=511); return K-1-i
def cl(x): return np.clip(np.floor(x),0,K-1).astype(int)
def quant(q):
    t=np.abs(q).max(-1,keepdims=True); s=np.where(t>0,t/127,1); r=np.rint(q/s); return r*s
for n in (16667,87381):
    print(f'== {n} tiles per card'); print('layer | today | signed same bins | signed, cut..end | signed, 8 x finer above the cut   (each: open %, tiles in or above the cut bin, in the bin)'); S=[]
    for l in SP:
        rng=np.random.default_rng(l); k=D[l][np.arange(n)%T]; k=k+rng.standard_normal(k.shape,np.float32)*(np.float32(.01)*np.abs(k).mean()); k*=np.float32(np.sqrt(128))/np.linalg.norm(k,axis=1,keepdims=True)
        kq=quant(k); err=np.linalg.norm(k-kq,axis=1)*1.00001; nk=np.linalg.norm(kq,axis=1)*1.00001
        q=g[f'L{l}_indexer_q'].astype(np.float32); w=g[f'L{l}_indexer_weights'].astype(np.float32); nq=np.linalg.norm(q,axis=1)
        w=w if abs(w).max()<.02 else w/np.sqrt(2048)
        A=(abs(w)*nq).sum()*1.00001; P=(np.maximum(w,0)*nq).sum()*1.00001; N=(np.maximum(-w,0)*nq).sum()*1.00001
        s=np.maximum(k@q.T,0)@w; r=[]
        for two in (0,1):
            q1=quant(q); q2=q1+quant(q-q1) if two else q1; B=(abs(w)*np.linalg.norm(q-q2,axis=1)).sum(); sh=np.maximum(kq@q2.T,0)@w; E=err*A+nk*B+1e-5*A*nk
            assert (abs(sh-s)<=E).all()
            if two: continue
            for lo,hi,mode in ((0,A*NM,0),(-N*NM,P*NM,0),(-N*NM,P*NM,1),(-N*NM,P*NM,2)):   # today; signed, same bins twice; second bins from the cut to the end; second bins an eighth of the range above the cut
                per=K/(hi-lo+1e-30); f=lambda x: cl((x-lo)*per); c=cutbin(f(sh-E)); op=f(sh+E)>=c; lo2=lo+c/per
                f2=f if mode==0 else (lambda x: cl((x-lo2)*K/(hi-lo2+1e-30))) if mode==1 else (lambda x: cl((x-lo2)*8*per))
                b=f2(s[op]); cc=cutbin(b); r+=[100*op.mean(),(b>=cc).sum(),(b==cc).sum()]
        S.append(r); print(f'L{l:<3} {(w<0).sum():3d}/16 s>0 {100*(s>0).mean():5.1f}% |',' | '.join(f'{r[z]:6.1f} {r[z+1]:6d} {r[z+2]:6d}' for z in (0,3,6,9)))
    print('mean        |',' '.join(f'{x:8.1f}' for x in np.mean(S,0)))
