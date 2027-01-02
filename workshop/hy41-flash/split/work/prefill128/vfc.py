# vfc.py   weighted latents, 64 rows: simulator for today's and the new kernel over the positions of a text of 1920 tokens
import sys,struct; sys.path[:0]=['/srv/dev/projects/irongate/sim']; import numpy as np,card,isa,hashlib
B='/srv/dev-bulk/builds/hy41/'; F={'today':B+'prefill/engine_v15/mod/vj_hy41_prefill_attn.hsaco','new':B+'split9/p128/dense/vj_hy41_prefill_vals.hsaco'}; C={k:isa.Code(v) for k,v in F.items()}
for k,v in F.items(): print('module',k,hashlib.sha256(open(v,'rb').read()).hexdigest()[:16],flush=True)
N=64; G=2
def cw(nh,W):
    if W<=1: return 1
    k=min(8,W)
    while k>1 and nh*8*G*(k-1)>=960: k-=1
    return (W+k-1)//k
for sp,pos in [(0,p) for p in (0,64,128,192,256,320,384,448,512,1024)]+[(1,p) for p in (0,64,128,192,256,320,448,640,896,1216,1536,1856,1984)]:
    nh=11 if sp else 22; W=(pos+N+63)//64 if sp else 9; r=np.random.default_rng(5); rows=pos+N if sp else 1024; cache=r.normal(0,1,rows*576).astype('f2'); e=r.random((G,nh,W*64,32)).astype('f4'); f=r.random((G,nh,W,32)).astype('f4'); s=[]
    for who in ('today','new'):
        if who=='today': c=cw(nh,W); K=-(-W//c); kn,grid,b='vj_hy41_pre_values_v2',(nh*512,G*K,1),256
        else: c=128; K=-(-(pos+N if sp else min(pos+N,544))//128); kn,grid,b='vj_hy41_pre_vals_'+('sparse' if sp else 'wparts'),(nh*512,G*K,1),64
        A=[cache,e,f,np.zeros(G*nh*512*32,'f4'),np.zeros(G*nh*512*32*K,'f4'),np.zeros(G*nh*8,'u4')]; q=0x100000000; at=[]; mem=[]
        for a in A: at.append(q); mem.append((q,a.reshape(-1).view('u1'))); q=(q+a.nbytes+0x3fffff)&~0x1fffff
        x=card.launch(C[who],kn,struct.pack('<6Q6I',*at,pos,nh,W,sp,c,K),grid,(b,1,1),mem,dry=False,threads=1,par=dict(dram=520.)); s+=[K,round(x['us'],1)]
    print('R',sp,pos,*s,flush=True)
print('DONE')
