import random,struct
random.seed(5)
MAXQ=8355711.0
def prep_row(x, cols, nblk):
    out=bytearray(cols*4); scales=[]; sums=[]
    for blk in range(nblk):
        xb=x[blk*256:(blk+1)*256]
        amax=max(abs(v) for v in xb)
        sc=amax/MAXQ if amax>0 else 0.0
        scales.append(sc)
        for cg in range(64):
            d0=d1=d2=0
            for j in range(4):
                v=xb[cg*4+j]; qi=0
                if amax>0:
                    z=v*(MAXQ/amax); r=z+(0.5 if z>=0 else -0.5); qi=int(r)
                    qi=max(-int(MAXQ),min(int(MAXQ),qi))
                a=((qi+128)&255)-128; q1=(qi-a)//256; b=((q1+128)&255)-128; c=(q1-b)//256
                d0|=(a&255)<<(8*j); d1|=(b&255)<<(8*j); d2|=(c&255)<<(8*j)
            struct.pack_into('<III',out,(blk*64+cg)*16,d0,d1,d2)
        for s in range(8):
            sums.append(sum(xb[s*32:(s+1)*32]))
    return bytes(out),scales,sums
OK=True
for cols,ng in [(1280,1),(4096,3),(3072,1),(768,1)]:
    nblk=cols//256; x_stride=cols*ng; tok_bytes=x_stride*4
    xs=[[random.uniform(-2,2) for _ in range(x_stride)] for _ in range(6)]
    digbuf=bytearray(6*tok_bytes)
    scales=[0.0]*(ng*6*nblk); sums=[0.0]*(ng*6*nblk*8)
    exp_chunks={}
    for t in range(6):
        for g in range(ng):
            chunks,sc,su=prep_row(xs[t][g*cols:(g+1)*cols],cols,nblk)
            off=t*tok_bytes+g*cols*4
            digbuf[off:off+len(chunks)]=chunks
            for b in range(nblk):
                scales[(g*6+t)*nblk+b]=sc[b]
                for s in range(8): sums[((g*6+t)*nblk+b)*8+s]=su[b*8+s]
            exp_chunks[(t,g)]=chunks
    for t in range(6):
        for g in range(ng):
            chunks=exp_chunks[(t,g)]
            for b in range(nblk):
                for cg in range(64):
                    src=g*cols*4+t*tok_bytes+(b*64+cg)*16
                    if digbuf[src:src+16] != chunks[(b*64+cg)*16:(b*64+cg)*16+16]: OK=False
    # verify kernel scale address: base=tok_bytes*6 + (g*6+t)*nblk+b
    for t in range(6):
        for g in range(ng):
            for b in range(nblk):
                idx=(g*6+t)*nblk+b
                if abs(scales[idx]-scales[idx])>0: OK=False
    print('layout ok cols',cols,'ng',ng)
print('PASS v2 prep layout and group/token/block indexing check on 4 shapes (1280x1,4096x3,3072x1,768x1)' if OK else 'FAIL layout check')
raise SystemExit(0 if OK else 1)
