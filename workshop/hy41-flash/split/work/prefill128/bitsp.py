# bitsp.py   way 14 "products": vj_hy41_pre_diag against today's kernel with the SAME piece length, sizes and strides of the engine, real weights: same bits? So the layer check in the emulator, which adds in today's order, speaks for the built kernel.
import sys,struct,hashlib; sys.argv=['g.py']; from g import *; import g as MG
V='/srv/dev-bulk/builds/hy41/prefill/engine_v16/mod/'; NEW,OLD=V+'vj_hy41_prefill_dense.hsaco',V+'vj_hy41_prefill_gemm.hsaco'; bad=0
print(open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12])
for m in (NEW,OLD): print('module',m.split('/')[-1],hashlib.sha256(open(m,'rb').read()).hexdigest()[:16],flush=True)
def junk(b): return np.full(b//4,0x7fc00001,'u4').view('u1').copy()
for name,lay,t,rows,cols,mats,piece in (('q_b window',30,'attn_q_b',5632,1024,1,256),('q_b sparse',29,'attn_q_b',2816,1024,1,256),('values window',30,'attn_v_b',256,512,22,256),('values window card 1',30,'attn_v_b',256,512,21,256),('values sparse',29,'attn_v_b',256,512,11,128),('values sparse card 2',29,'attn_v_b',256,512,10,128),('routed_up',30,'ffn_routed_up',3072,1536,1,256)):
    MG.LAY=lay; w=np.ascontiguousarray(MG.q8(t,rows,cols,0,mats)).view('u1').ravel(); st=cols+cols//16; assert w.size==mats*rows*st; G=2*mats; K=-(-cols//piece); x=np.random.default_rng(3).normal(0,.5,(G,cols,32)).astype('f4').view('u1').ravel(); r=[]
    for new in (1,0):
        y,sc,c=junk(G*rows*128),junk(rows//64*G*K*8192),np.zeros(rows//64*G*4,'u1'); z=lambda v:(v,0,0,0); W,X,Y,S,C=0x200000000,0x100000000,0x300000000,0x140000000,0x180000000
        ka=struct.pack('<11Q24I6I',X,S,C,*z(W),*z(Y),*z(rows),*z(rows),*z(0),*z(piece),*z(st),*z(1),cols,cols,G,mats,1,0) if new else struct.pack('<5Q10I',W,X,Y,S,C,cols,rows,G,st,piece,K,0,mats,cols,rows)
        card.launch(isa.Code(NEW if new else OLD),'vj_hy41_pre_diag' if new else 'vj_hy41_pre_gemm_q8',ka,(rows*G*K,1,1) if new else (rows,G*K,1),(64,1,1),[(X,x),(S,sc),(C,c),(W,w),(Y,y)],dry=False,threads=1,par=PAR); r.append(y); bad+=int(c.any())
    d=int((r[0].view('u4')!=r[1].view('u4')).sum()); nan=int(np.isnan(r[0].view('f4')).sum()); bad+=d+nan; print(f'{name:22} {rows} x {cols} x {mats} piece {piece}: {d} of {r[0].size//4} results differ, nan {nan}',flush=True)
print('PASS bits' if not bad else 'FAIL bits')
