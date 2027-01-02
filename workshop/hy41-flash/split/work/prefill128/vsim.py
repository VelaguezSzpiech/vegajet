# vsim.py [w|s] ...   weighted latents: today's kernel (engine_v15) against the draft vals.hip, 128 rows, random cache and probabilities with zeros where a token must not see. SIMULATED us, error against double.
import os,sys,struct; sys.path[:0]=['/srv/dev/projects/irongate/sim']; import numpy as np,card,isa
B='/srv/dev-bulk/builds/hy41/'; OLD=isa.Code(B+'prefill/engine_v15/mod/vj_hy41_prefill_attn.hsaco'); NEW=isa.Code(B+'split9/p128/dense/vals.hsaco'); N=128; G=4
import hashlib; print('vals.hsaco',hashlib.sha256(open(B+'split9/p128/dense/vals.hsaco','rb').read()).hexdigest()[:16],flush=True)
def go(sp,pos,nh,W,forms):
    r=np.random.default_rng(5); rows=pos+N if sp else 1024; cache=r.normal(0,1,((rows+3)//4*4*576,)).astype('f2'); P=np.arange(W*64); e=r.random((G,nh,W*64,32)).astype('f4'); f=(r.random((G,nh,W,32))*.01).astype('f4')
    for g in range(G):
        p0=pos+g*32; first=0 if sp or p0<512 else p0-512; p=first+P
        for t in range(32): e[g,:,~((p<=p0+t)&(bool(sp)|(p+512>p0+t))),t]=0
    want=np.zeros((G,nh,512,32))
    for g in range(G):
        p0=pos+g*32; first=0 if sp or p0<512 else p0-512; p=first+P; p=p[p<p0+32]; c=(cache.reshape(-1,576,4).transpose(0,2,1).reshape(-1,576)[p] if sp else cache.reshape(1024,576)[p&1023])[:,:512].astype('f8')
        for h in range(nh): want[g,h]=c.T@(e[g,h,:len(p)].astype('f8')*np.repeat(f[g,h].astype('f8'),64,0)[:len(p)])
    for name,ch in forms:
        old=name=='today'; mem=[]; q=0x100000000; K=-(-W//ch) if old else -(-W*64//ch); lat=np.full(G*nh*512*32,np.nan,'f4'); cnt=np.zeros(1<<14,'u4'); A=[cache,e,f,lat,np.zeros(G*nh*512*32*K,'f4'),cnt]; at=[]
        for a in A: at.append(q); mem.append((q,a.reshape(-1).view('u1'))); q=(q+a.nbytes+0x3fffff)&~0x1fffff
        ka=struct.pack('<6Q6I',*at,pos,nh,W,sp,ch,K)
        a=(OLD,'vj_hy41_pre_values_v2',ka,(nh*512,G*K,1),(256,1,1)) if old else (NEW,'vj_hy41_pre_vals_'+('sparse' if sp else 'window'),ka,(nh*512,G*K,1),(64,1,1))
        x=card.launch(*a,mem,dry=False,threads=1,par=dict(dram=520.)); d=lat.reshape(want.shape).astype('f8')
        print(f"{'sparse' if sp else 'window'} pos {pos} heads {nh} {name} pieces {K}: {x['us']:.1f} us, error {np.linalg.norm(d-want)/np.linalg.norm(want):.2e}, nan {int(np.isnan(d).sum())}, counters {'zero' if not cnt.any() else 'LEFT'}",flush=True)
for z in sys.argv[1:]:
    if z=='w': go(0,5120,22,9,[('today',5),('today',9),('new',576)])
    if z=='s': go(1,1920,11,32,[('today',11),('new',512),('new',1024)])
