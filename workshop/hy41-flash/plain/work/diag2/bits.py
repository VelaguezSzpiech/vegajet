"""bits.py LAYER sparse|window [exact|full64]   vj_hy41_pre_diag_v2 (and Engram kv, index k, layer 0) with the piece lengths of the exact way against today's kernels (gemm_q8, _multi through gemm_q8, gemm_f32): machine code of the engine modules, 64 rows, real weights.
x: normal numbers, every 5th token with extreme ones (inf, nan, denormal, 3e38). Text rows 64, 63, 31, 1: the rest filler zeros. NaN is compared as NaN, everything else bit by bit. full64: the control, the pieces of full64 must be caught wherever they differ."""
import sys,struct,os,json,hashlib; L=int(sys.argv[1]); sp=sys.argv[2]=='sparse'; CTL=sys.argv[3:]==['full64']; os.environ['L']=str(L); os.environ['N']='64'; sys.argv=['g.py']; sys.path.insert(0,'/srv/dev/projects/hy41-flash/split/work/prefill128'); from g import *
M='/srv/dev-bulk/builds/hy41/plain/engine_sites1/mod/'; NEW,OLD='/srv/dev-bulk/builds/hy41/plain/diag2-out/mod/vj_hy41_prefill_diag2.hsaco',M+'vj_hy41_prefill_gemm.hsaco'; cn,co=isa.Code(NEW),isa.Code(OLD); bad=cases=0; caught=[]; missed=[]
print('simulator',open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12],'modules',*[hashlib.sha256(open(m,'rb').read()).hexdigest()[:12] for m in (NEW,OLD)])
X=np.array([0,-0.,1e-45,-1e-42,1e-38,1e18,-3e19,3e38,np.inf,-np.inf,np.nan,1,-1,16777216,1e-7,65504],'f4'); junk=lambda b: np.full(b//4,0x7fc00001,'u4').view('u1').copy(); z=lambda v:(list(v)+[0]*4)[:4]
def one(name,specs,mats=1):     # specs: tensor, rows, cols, flags, piece of today, piece of full64
    global bad,cases; G=2*mats; cols=specs[0][2]; ms=[]
    for t,rows,c,f,ch,cf in specs:
        F=t=='ffn_gate_inp'; st=c*4 if F else (c+c//16+63)//64*64; w=f32(t,rows,c) if F else q8(t,rows,c,mats=mats); w=np.ascontiguousarray(w).view('u1').reshape(rows*mats,-1); ms.append((t,rows,f,cf if CTL else ch,0 if F else 1,st,np.ascontiguousarray(np.pad(w,((0,0),(0,st-w.shape[1])))).ravel()))
    K=[-(-cols//m[3]) for m in ms]; tiles=sum(m[1]//64*G for m in ms); waves=sum(m[1]//64*G*k for m,k in zip(ms,K))
    for text in ((64,) if CTL else (64,63,31,1)):
        r=np.random.default_rng(L*100+text); x=r.normal(0,.5,(G,cols,32)).astype('f4'); x[:,:,::5]=np.where(r.random((G,cols,7))<.002,X[r.integers(0,16,(G,cols,7))],x[:,:,::5])
        for g in range(2): x[g*mats:(g+1)*mats,:,max(0,min(32,text-32*g)):]=0
        def run(code,kn,ka,grid,ys,sc,cnt,ws): return card.launch(code,kn,ka,grid,(64,1,1),[(0x100000000,x.view('u1').ravel()),(0x140000000,sc),(0x180000000,cnt)]+[(0x200000000+(i<<28),w) for i,w in enumerate(ws)]+[(0x300000000+(i<<28),y) for i,y in enumerate(ys)],dry=False,threads=2,par=PAR,timed=text==64)
        yn=[junk(m[1]*G*128) for m in ms]; cnt=np.zeros(tiles*4,'u1'); I=range(len(ms))
        ka=struct.pack('<11Q24I6I',0x100000000,0x140000000,0x180000000,*z(0x200000000+(i<<28) for i in I),*z(0x300000000+(i<<28) for i in I),*z(m[1] for m in ms),*z(m[1] for m in ms),*z(m[2] for m in ms),*z(m[3] for m in ms),*z(m[5] for m in ms),*z(m[4] for m in ms),cols,cols,G,mats,len(ms),0)
        un=run(cn,'vj_hy41_pre_diag_v2',ka,(waves*64,1,1),yn,junk(waves*8192),cnt,[m[6] for m in ms]); uo=0; bad+=int(cnt.any())
        for m,y,s in zip(ms,yn,specs):
            k=-(-cols//s[4]); o=junk(m[1]*G*128); c=np.zeros(m[1]//64*G*4,'u1'); ka=struct.pack('<5Q10I',0x200000000,0x100000000,0x300000000,0x140000000,0x180000000,cols,m[1],G,m[5],s[4],k,m[2],mats,cols,m[1])
            t=run(co,'vj_hy41_pre_gemm_q8' if m[4] else 'vj_hy41_pre_gemm_f32',ka,(m[1],G*k,1),[o],junk(m[1]*G*k*128),c,[m[6]]); uo+=t['us'] if text==64 else 0
            a,b=o.view('f4'),y.view('f4'); d=int(((o.view('u4')!=y.view('u4'))&~(np.isnan(a)&np.isnan(b))).sum()); cases+=1
            if CTL and s[4]!=s[5]: (caught if d else missed).append(m[0])
            else: bad+=d
            print(f'layer {L} {name:12} {m[0]:16} {m[1]} x {cols} x {mats} piece {m[3]} (today {s[4]}) text rows {text}: {d} of {a.size} differ, finite {np.isfinite(b).mean():.3f}',flush=True)
        if text==64: print(f'   simulated us: today one by one {uo:.0f}, diag {un["us"]:.0f}',flush=True)
def choose(rows,cols,mats=1):                              # pf::choose_chunk at 64 rows
    ch=min(cols,512); b=rows//64*2*mats
    while ch>64 and b*-(-cols//ch)<480:
        n=max(64,(ch//2)&~63)
        if -(-cols//n)>24: break
        ch=n
    return ch
h=11 if sp else 22; nv=h*256
A=[('q_b',[('attn_q_b',nv,1024,0,128 if sp else 256,256)]),('qa+gate+kv_a',[('attn_q_a',1024,3072,0,512,512),('attn_gate',nv,3072,0,512,512),('attn_kv_a_mqa',576,3072,0,128,256)]),('out',[('attn_output',3072,nv,0,512,512)])]
F=[('routed up',[('ffn_routed_up',3072,1536,0,256,256)]),('shared down',[('ffn_down_shexp',3072,512,0,64,128)]),('router+rd+sh',[('ffn_routed_down',1536,3072,1,512,512),('ffn_gate_shexp',512,3072,0,512,512),('ffn_up_shexp',512,3072,0,512,512),('ffn_gate_inp',512,3072,1,128,128)])]
for n,s in A+(F if L else []): one(n,s)
one('values',[('attn_v_b',256,512,0,64 if sp else 128,128 if sp else 256)],h)
# the products that still have today's kernel: piece of today, for the control another one
if sp: one('index k',[('indexer.attn_k',128,3072,1,choose(128,3072),2*choose(128,3072))])
if L==0: one('dense gate+up',[('ffn_gate',4608,3072,0,512,256),('ffn_up',4608,3072,0,512,256)]); one('dense down',[('ffn_down',3072,4608,0,512,256)])
if f'blk.{L}.engram_kv.weight' in T: one('engram kv',[('engram_kv',15360,1536,0,512,256)])
if CTL: print('CONTROL caught',caught,'missed',missed)
print('LAYER',L,'CASES',cases,'PASS bits' if not bad and not missed else 'FAIL bits')
