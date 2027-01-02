"""sites.py  the four launches of a mixing site at 128 rows, module of engine_v13 (old text) against pq/v10 (same source file as prefill/src today): bits and time. Synthetic streams, sum and weights."""
import sys,struct; sys.path[:0]=['/srv/dev/projects/irongate/sim']
import numpy as np,card,isa
B='/srv/dev-bulk/builds/hy41/'; MOD={'engine_v13':B+'prefill/engine_v13/mod/','pq/v10':B+'pq/v10/'}; N=128; G=4; res={}
for nm,d in MOD.items():
    C=isa.Code(d+'vj_hy41_prefill_attn.hsaco'); r=np.random.default_rng(7); mem=[]; p=0x100000000
    def put(a):
        global p; q=p; mem.append((q,a.view('u1').ravel())); p=(p+a.nbytes+0x3fffff)&~0x1fffff; return q
    f=lambda n,m=0.,s=1.: r.normal(m,s,n).astype('f4')
    part=f(N*3072); st=f(N*12288); post=np.zeros(N*8,'f4'); post[:]=r.random(N*8); out=np.zeros(N*3072,'f4'); cnt=np.zeros(4096,'u4'); sc=np.zeros(G*(11*48+6)*32*2,'f4')
    ka=struct.pack('<16Q2I',put(part),0,0,0,0,0,put(st),put(f(3072,.5,.1)),put(post),put(f(8*12288,0,.01)),put(f(2,1,.1)),put(f(8)),put(f(3072,1,.1)),put(out),put(sc),put(cnt),8,48)
    us=[card.launch(C,'vj_hy41_pre_site_'+k,ka,(48*256,G,1),(256,1,1),mem,dry=False,threads=1,par=dict(dram=520.))['us'] for k in ('part','mix','out','norm')]
    res[nm]=[a.tobytes() for a in (st,post,out,sc)]; print(nm,'part mix out norm us',' '.join(f'{u:.1f}' for u in us),'sum %.1f'%sum(us),'finite',bool(np.isfinite(out).all()),'nonzero',bool(np.any(out)),flush=True)
a,b=res.values(); print('bits streams, post, out, partial sums equal:',[x==y for x,y in zip(a,b)])
