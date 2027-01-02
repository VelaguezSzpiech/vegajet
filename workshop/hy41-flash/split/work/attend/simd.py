# sim.py MODULE KERNELSUFFIX(w32|s32|w16|s16) SPARSE POS HEADS   attend at 64 rows: today against new, simulator. All results compared bit by bit (e, mz, f), NaN before, counters zero.
import sys,struct; sys.path[:0]=['/srv/dev/projects/irongate/sim']; import numpy as np,card,isa
mod,suf,sp,pos,nh=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); G=2; W=(pos+64+63)//64 if sp else 9; r=np.random.default_rng(7); PAR=dict(dram=520.)
B='/srv/dev-bulk/builds/hy41/'; old=B+'prefill/engine_v16/mod/vj_hy41_prefill_attn.hsaco'; new=B+f'split9/at/{mod}.hsaco'
qh=r.normal(0,1.5,(G,nh,576,32)).astype('f4'); npos=2048 if sp else 1024; cache=r.normal(0,1.5,(nh and 1,npos,576)).astype('f2')[0]
# keys of positions behind the batch are never written: NaN
if sp: c=cache.copy(); c[pos+64:]=np.nan; cache=np.ascontiguousarray(c.reshape(npos//4,4,576).transpose(0,2,1))
elif pos+64<1024: cache[pos+64:]=np.nan
if sp==0: cache.ravel()[::37]=np.frombuffer(r.integers(0,65536,cache.size,dtype='u2').astype('u2').tobytes(),'u2')[:cache.ravel()[::37].size].__and__(0x83ff).astype('u2').view('f2')
sinks=r.normal(0,1,nh).astype('f4'); u=lambda a: np.ascontiguousarray(a).view('u1').ravel().copy(); nan=lambda n: np.full(n//4,0x7fc00001,'u4').view('u1').copy()
def go(m,k,grid):
    X,C,S,E,M,F,N=[0x100000000+i*0x40000000 for i in range(7)]; e,mz,f,n=nan(G*nh*W*8192),nan(G*nh*W*256),nan(G*nh*W*128),np.zeros(G*nh*4,'u1')
    t=card.launch(isa.Code(m),k,struct.pack('<7Q4I',X,C,S,E,M,F,N,pos,nh,W,sp),grid,(64,1,1),[(X,u(qh)),(C,u(cache)),(S,u(sinks)),(E,e),(M,mz),(F,f),(N,n)],dry=False,threads=1,par=PAR); assert not n.any(),'counters'; return t,e,mz,f
a=go(old,'vj_hy41_pre_score_v2',(nh*W*64,G,1)); b=go(new,dict(w='vj_hy41_pre_attend_window',s='vj_hy41_pre_attend_sparse').get(suf,'vj_hy41_pre_score_'+suf),(nh*W*64,G*(2 if suf[1:]!='32' else 1),1))
d=[int((x.view('u4')!=y.view('u4')).sum()) for x,y in zip(a[1:],b[1:])]; n=[int(np.isnan(x.view('f4')).sum()) for x in a[1:]]
print(f'{"sparse" if sp else "window"} position {pos} heads {nh} W {W}: today {a[0]["us"]:.1f} us, {suf} {b[0]["us"]:.1f} us, different words e/mz/f {d} of {[x.size//4 for x in a[1:]]}, NaN in today {n}',flush=True)
