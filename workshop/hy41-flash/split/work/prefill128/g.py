# g.py SHAPES ARM...   dense products of the prefill at 128 rows (N), real weights of layer L (Q8 or F32 from the GGUF), x normal; ARM = base | module name in split9/p128. us, error against double.
import os,sys,json,struct,pickle; sys.path[:0]=['/srv/dev/projects/irongate/sim']
import numpy as np,card,isa
B='/srv/dev-bulk/builds/hy41/'; H='/srv/dev/projects/hy41-flash/split/work/prefill128/'; N=int(os.environ.get('N','128')); LAY=int(os.environ.get('L','30')); PAR=dict(dram=float(os.environ.get('DRAM','520')),**json.loads(os.environ.get('PX','{}')))
base,T=json.load(open(H+'tensors.json')); T={t[0]:t for t in T}
sys.path.insert(0,H); G='/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf'
def q8(name,rows,cols,first=0,mats=1,ccut=None):       # rows of our layout: int8[cols] | f16[cols/32], cut to the stride
    n,sh,t,o=T[f'blk.{LAY}.{name}.weight']; C=sh[0]; bb=C//32*34; f=open(G,'rb'); f.seek(base+o+first*bb); d=np.frombuffer(f.read(mats*rows*bb),'u1').reshape(mats*rows,C//32,34)[:,:cols//32]
    return np.concatenate([d[:,:,2:].reshape(mats*rows,cols),d[:,:,:2].reshape(mats*rows,-1)],1)
def f32(name,rows,cols): n,sh,t,o=T[f'blk.{LAY}.{name}.weight']; f=open(G,'rb'); f.seek(base+o); return np.frombuffer(f.read(rows*cols*4),'f4').reshape(rows,cols)
# name: rows list, cols, chunk at 128, mats, token major flags, launches a token-batch (window layers, sparse layers, all, moe)
S={'qa_gate':([('attn_q_a',1024,0),('attn_gate',5632,0)],3072,512,1,[0,0]),'qa_gate_sp':([('attn_q_a',1024,0),('attn_gate',2816,0)],3072,512,1,[0,0]),'kv_a':([('attn_kv_a_mqa',576,0)],3072,128,1,[0]),'q_b':([('attn_q_b',5632,0)],1024,512,1,[0]),
   'k_b':([('attn_k_b',512,0)],192,64,22,[0]),'v_b':([('attn_v_b',256,0)],512,256,22,[0]),'out':([('attn_output',3072,0)],5632,512,1,[0]),'rd_sh':([('ffn_routed_down',1536,1),('ffn_gate_shexp',512,0),('ffn_up_shexp',512,0)],3072,512,1,[1,0,0]),
   'sh_down':([('ffn_down_shexp',3072,0)],512,0,1,[0]),'routed_up':([('ffn_routed_up',3072,0)],1536,0,1,[0]),'router':([('ffn_gate_inp',512,1)],3072,0,1,[1])}
def chunk(rows,cols,mats):
    ch=min(cols,512); b=rows//64*(N//32)*mats; k=lambda c:-(-cols//c)
    while ch>64 and b*k(ch)<480:
        nx=max(64,(ch//2)&~63)
        if nx==ch or k(nx)>24: break
        ch=nx
    if cols==1536 and ch==256 and b*6<480: ch=192
    if cols==192 and ch>64 and b<480: ch=64
    return ch
def run(nm,arm):
    W,cols,_,mats,fl=S[nm]; F=nm=='router'; rows=[w[1] for w in W]; R=sum(rows); ch=128 if nm=='kv_a' else chunk(R,cols,mats); ch=int(os.environ.get('CH',ch)); K=-(-cols//ch); G4=N//32
    if F: M=[f32(W[0][0],512,cols)]; raw=[M[0].copy().view('u1').reshape(512,-1)]; stride=cols*4
    else: raw=[q8(w[0],w[1],cols,mats=mats) for w in W]; stride=(cols+cols//16+63)//64*64
    if not F: raw=[np.pad(r,((0,0),(0,stride-r.shape[1]))) for r in raw]
    xc={'k_b':256}.get(nm,cols); g=np.random.default_rng(3); x=g.normal(0,.5,(G4*mats,xc,32)).astype('f4'); yr={'k_b':576}.get(nm,None)
    yr=[yr or r for r in rows]; mem=[]; p=0x100000000
    def put(a): 
        nonlocal p; q=p; mem.append((q,a)); p=(p+a.nbytes+0x1fffff)&~0x1fffff; return q
    pw=[put(np.ascontiguousarray(r).ravel()) for r in raw]; px=put(x.view('u1').ravel()); y=[np.zeros(G4*mats*q*128,'u1') for q in yr]; py=[put(a) for a in y]; sc=np.zeros(G4*mats*R*K*128,'u1'); ps=put(sc); cnt=np.zeros(G4*mats*R//64*4,'u1'); pc=put(cnt)
    multi=len(W)>1; pre='vj_hy41_pre_gemm_' if arm=='base' else 'vj_hy41_pre_rot_'; kn=pre+('f32' if F else 'q8_multi' if multi else 'q8'); mod=B+'prefill/engine_v10/mod/vj_hy41_prefill_gemm.hsaco' if arm=='base' else B+f'split9/p128/{arm}.hsaco'
    if multi: z=lambda v:(list(v)+[0,0,0])[:3]; ka=struct.pack('<9Q12I',px,ps,pc,*z(pw),*z(py),*z(rows),*z(fl),cols,G4,stride,ch,K,len(W))
    else: ka=struct.pack('<5Q10I',pw[0],px,py[0],ps,pc,cols,R,G4*mats,stride,ch,K,fl[0],mats,xc,yr[0])
    r=card.launch(isa.Code(mod),kn,ka,(R//64*64,G4*mats*K,1),(64,1,1),mem,dry=False,threads=1,par=PAR); err=0
    for i,(w,_y) in enumerate(zip(W,y)):
        a=raw[i]; 
        D=M[0].astype('f8')[None] if F else (a[:,:cols].view('i1').astype('f8').reshape(-1,cols//32,32)*np.ascontiguousarray(a[:,cols:cols+cols//16]).view('f2').astype('f8')[:,:,None]).reshape(mats,rows[i],cols)
        o=_y.view('f4').reshape((G4*mats,32,yr[i]) if fl[i] else (G4*mats,yr[i],32)); o=o.transpose(0,2,1) if fl[i] else o
        for q in (0,G4*mats-1): t=D[q%mats]@x[q][:cols].astype('f8'); err=max(err,float(np.linalg.norm(o[q][:rows[i]]-t)/np.linalg.norm(t)))
    fl_us=R*cols*mats*N/(60*64*1725)
    print(f'{nm:10} {arm:7} N{N} waves {R//64*G4*mats*K:5} chunks {K:2} us {r["us"]:7.1f} at full arithmetic {fl_us:6.1f} ({fl_us/r["us"]:.0%}) relL2 {err:.1e} zero {int(not cnt.any())} alu {r["alu"]/1e6:.1f} lds/mem stalls {r["stall_mem"]:.0f} dram {r["dram_b"]/1e6:.0f} l2 {r["l2_b"]/1e6:.0f} MB l1 {r["l1_b"]/1e6:.0f} ta {r["ta"]:.2f} waves/SIMD {r["waves_simd"]}',flush=True); return r['us']
if __name__=='__main__':
    for n in (sorted(S) if sys.argv[1]=='all' else sys.argv[1].split(',')):
        for a in sys.argv[2:]: run(n,a)
