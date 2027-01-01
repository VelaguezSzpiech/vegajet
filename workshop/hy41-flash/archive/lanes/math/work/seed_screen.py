# ESTIMATE only: real GGUF output, exact seed sensitivity against approximate (NumPy order) logits.
# Usage: OPENBLAS_NUM_THREADS=1 python3 -B seed_screen.py gguf offset x12.bin
import sys
import numpy as np
x = np.fromfile(sys.argv[3], dtype='<f4').reshape(-1,3072).T.copy()
assert x.shape == (3072,12)
w = np.memmap(sys.argv[1], dtype='<u2', offset=int(sys.argv[2]), shape=(120832,3072), mode='r')
xn = np.linalg.norm(x,axis=0)*1.0005

def screen(W,bits,block):
    m=2**(bits-1)-1
    weight=W.reshape(-1,block)
    peak=np.abs(weight).max(axis=1,keepdims=True)
    # only auxiliary screen metadata uses fp16, error measured after conversion
    if block==3072:
        scale=peak/m
    else:
        scale=(peak/m).astype(np.float16).astype(np.float32)
    scale=np.maximum(scale,2**-24)
    A=np.clip(np.rint(weight/scale),-m,m)*scale
    A=A.reshape(-1,3072)
    E=np.linalg.norm(W-A,axis=1)+2**-13*(np.linalg.norm(W,axis=1)+np.linalg.norm(A,axis=1))
    v=A@x
    return v, v+(E*1.0001)[:,None]*xn, v-(E*1.0001)[:,None]*xn

def scope(first,rows):
    variants=[(8,3072),(7,3072),(6,3072),(6,256),(6,128),(6,64),(6,32),(5,32)]
    parts={a:[] for a in variants}; scores=[]
    for i in range(first,first+rows,256):
        W=(w[i:min(i+256,first+rows)].astype(np.uint32)<<16).view('f')
        scores.append(W@x)
        for a in variants: parts[a].append(screen(W,*a))
    Y=np.vstack(scores); tiles=rows//64; idx=np.arange(x.shape[1]); r=np.arange(rows)
    for bits,block in variants:
        A,H,L=map(np.vstack,zip(*parts[bits,block]));assert np.all((Y<=H)&(Y>=L))
        seed=Y[A.argmax(0),idx];best=Y.max(0)
        cost=rows*(bits*384+8+(0 if block==3072 else 6144//block))
        assert np.all(H.max(0)>=best)
        counts=[]
        for T in (L.max(0),seed,best):
            kept=H>=T
            # Compare contiguous tile replay with transposed tiles, and a fixed bijection mixing high and low bits.
            stripe=kept.reshape(64,tiles,-1).sum(0).max(0)
            hashed=np.zeros((tiles,12),np.int32)
            np.add.at(hashed, ((r//64)+(r%64)*167)%tiles,kept)
            serial=kept.reshape(tiles,64,-1).sum(1).max(0)
            n=kept.sum(0)
            counts.append((int(np.median(n)),int(n.max()),int(serial.max()),int(stripe.max()),int(hashed.max())))
        print('ESTIMATE',first,bits,block,round(cost/1e6,2),'MB','seed_correct',int((seed==best).sum()),'no_seed,seed,oracle',*counts,flush=True)
for begin,n in [(0,40320),(40320,40256),(80576,40256)]: scope(begin,n)
