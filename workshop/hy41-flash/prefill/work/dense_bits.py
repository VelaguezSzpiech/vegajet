import sys; sys.path.insert(0,'/srv/dev/projects/hy41-flash/split/work/prefill128')
# bits.py   vj_hy41_pre_diag of the engine module against today's kernels with the same piece length: same bits? Real weights of layer 30, simulator, every address checked.
import sys,struct; sys.argv=['g.py']; from g import *
NEW=B+'prefill/engine_v15/mod/vj_hy41_prefill_dense.hsaco'; OLD=B+'prefill/engine_v15/mod/vj_hy41_prefill_gemm.hsaco'; bad=0
def one(specs,n):                      # specs: (tensor, rows, cols, flags, chunk)
    global bad; G=n//32; cols=specs[0][2]; x=np.random.default_rng(5).normal(0,.5,(G,cols,32)).astype('f4'); mats=[]
    for t,rows,c,f,ch in specs:
        F=t=='ffn_gate_inp'; st=c*4 if F else (c+c//16+63)//64*64; w=(f32(t,rows,c) if F else q8(t,rows,c)); w=np.ascontiguousarray(w).view('u1').reshape(rows,-1); mats.append((t,rows,f,ch,0 if F else 1,st,np.pad(w,((0,0),(0,st-w.shape[1])))))
    def run(kn,mod,ka,grid,ys,sc,cnt,ws):
        mem=[(0x100000000,x.view('u1').ravel()),(0x140000000,sc),(0x180000000,cnt)]+[(0x200000000+(i<<28),w.ravel()) for i,w in enumerate(ws)]+[(0x300000000+(i<<28),y) for i,y in enumerate(ys)]
        return card.launch(isa.Code(mod),kn,ka,grid,(64,1,1),mem,dry=False,threads=1,par=PAR)['us']
    junk=lambda b: np.full(b//4,0x7fc00001,'u4').view('u1').copy()
    K=[-(-cols//m[3]) for m in mats]; tiles=sum(m[1]//64*G for m in mats); waves=sum(m[1]//64*G*k for m,k in zip(mats,K)); yn=[junk(m[1]*n*4) for m in mats]; cn=np.zeros(tiles*4,'u1'); z=lambda v:(list(v)+[0]*4)[:4]
    ka=struct.pack('<11Q24I6I',0x100000000,0x140000000,0x180000000,*z(0x200000000+(i<<28) for i in range(len(mats))),*z(0x300000000+(i<<28) for i in range(len(mats))),*z(m[1] for m in mats),*z(m[1] for m in mats),*z(m[2] for m in mats),*z(m[3] for m in mats),*z(m[5] for m in mats),*z(m[4] for m in mats),cols,cols,G,1,len(mats),0)
    run('vj_hy41_pre_diag',NEW,ka,(waves*64,1,1),yn,junk(waves*8192),cn,[m[6] for m in mats])
    for m,k,y in zip(mats,K,yn):
        o=junk(m[1]*n*4); c=np.zeros(m[1]//64*G*4,'u1'); ka=struct.pack('<5Q10I',0x200000000,0x100000000,0x300000000,0x140000000,0x180000000,cols,m[1],G,m[5],m[3],k,m[2],1,cols,m[1])
        run('vj_hy41_pre_gemm_q8' if m[4] else 'vj_hy41_pre_gemm_f32',OLD,ka,(m[1],G*k,1),[o],junk(m[1]*G*k*128),c,[m[6]])
        d=int((o.view('u4')!=y.view('u4')).sum()); nan=int(np.isnan(o.view('f4')).sum()); bad+=d+nan+int(c.any()); print(f'{m[0]:16} {m[1]} x {cols} rows {n} piece {m[3]}: {d} of {o.size//4} results differ, nan {nan}, counters {"zero" if not cn.any() and not c.any() else "LEFT"}',flush=True)
    bad+=int(cn.any())
print(open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12])
one([('ffn_down_shexp',3072,512,0,128)],64); one([('ffn_down_shexp',3072,512,0,512)],64)
one([('ffn_routed_down',1536,3072,1,256),('ffn_gate_shexp',512,3072,0,256),('ffn_up_shexp',512,3072,0,256),('ffn_gate_inp',512,3072,1,128)],32)
one([('attn_q_a',1024,3072,0,512),('attn_gate',2816,3072,0,512),('attn_kv_a_mqa',576,3072,0,256)],32)
one([('attn_output',3072,5632,0,512)],32); one([('attn_output',3072,2816,0,512)],32)
one([('attn_output',3072,5632,0,512)],64); one([('attn_output',3072,2816,0,512)],64)
import hashlib; print('module',hashlib.sha256(open(NEW,'rb').read()).hexdigest()[:12])
print('PASS bits' if not bad else 'FAIL bits')
