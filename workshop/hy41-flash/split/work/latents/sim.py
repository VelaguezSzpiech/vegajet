# sim.py MODULE w|s POS   weighted latents at 64 rows: today's kernel against the form with today's order; bits compared. L2: rate of the second-level cache (550: corrected with attend64a)
import os,sys,struct; sys.path[:0]=['/srv/dev/projects/irongate/sim']; import numpy as np,card,isa
B='/srv/dev-bulk/builds/hy41/'; OLD=isa.Code(B+'split9/a64/mod/vj_hy41_prefill_attn.hsaco'); NEW=isa.Code(B+f'split9/at/{sys.argv[1]}.hsaco'); V=isa.Code(B+'prefill/engine_v16/mod/vj_hy41_prefill_vals.hsaco'); N=64; G=2; PAR=dict(dram=520.,l2=float(os.environ.get('L2','550')))
sp=int(sys.argv[2]=='s'); pos=int(sys.argv[3]); nh=int(sys.argv[4]) if len(sys.argv)>4 else (11 if sp else 22); W=(pos+N+63)//64 if sp else 9
def cw(): 
    if W<=1: return 1
    k=min(8,W); base=nh*8*G
    while k>1 and base*(k-1)>=960: k-=1
    return (W+k-1)//k
r=np.random.default_rng(5); rows=2048 if sp else 1024; cache=r.normal(0,1,rows*576).astype('f2'); P=np.arange(W*64); e=r.random((G,nh,W*64,32)).astype('f4'); f=(r.random((G,nh,W,32))*.01).astype('f4')
for g in range(G):
    p0=pos+g*32; first=0 if sp or p0<512 else p0-512; p=first+P
    for t in range(32): e[g,:,~((p<=p0+t)&(bool(sp)|(p+512>p0+t))),t]=0
seen=pos+N if sp else min(pos+N,544); out=[]
for name in ('today','same','v128'):
    c=cw(); K=-(-W//c); ch=c
    if name=='same': ch=c*64
    if name=='v128': ch=128; K=-(-seen//128)
    lat=np.full(G*nh*512*32,np.nan,'f4'); cnt=np.zeros(4096,'u4'); A=[cache,e,f,lat,np.full(G*nh*512*32*K,np.nan,'f4'),cnt]; at=[];mem=[];q=0x100000000
    for a in A: at.append(q); mem.append((q,a.reshape(-1).view('u1'))); q=(q+a.nbytes+0x3fffff)&~0x1fffff
    ka=struct.pack('<6Q6I',*at,pos,nh,W,sp,ch,K); old=name=='today'
    x=card.launch(OLD if old else NEW if name=='same' else V,'vj_hy41_pre_values_v2' if old else 'vj_hy41_pre_'+('same_' if name=='same' else '')+'vals_'+('sparse' if sp else 'window' if name=='same' else 'wparts'),ka,(nh*512,G*K,1),((256 if old else 64),1,1),mem,dry=False,threads=1,par=PAR)
    assert not cnt.any(); out.append((lat,x,K))
l=lambda z:z.view('u4'); print(f'{"sparse" if sp else "window"} {pos} W {W}: today {out[0][1]["us"]:.1f} us ({out[0][2]} pieces), same order {out[1][1]["us"]:.1f} ({out[1][2]}), other order {out[2][1]["us"]:.1f} ({out[2][2]}); different words {int((l(out[0][0])!=l(out[1][0])).sum())} and {int((l(out[0][0])!=l(out[2][0])).sum())} of {lat.size}, NaN {int(np.isnan(out[1][0]).sum())}',flush=True)
