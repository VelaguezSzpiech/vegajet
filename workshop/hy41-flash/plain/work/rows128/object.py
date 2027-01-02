"""object.py ROWS  the built object vj_hy41_prefill_relay.hsaco in the simulator (real instructions, hazard check): each launch of each card alone, boxes filled as the other cards would, every byte it leaves compared with numpy."""
import os,sys,struct; sys.path[:0]=['/srv/dev/projects/irongate/sim']
import numpy as np,card,isa
N=int(sys.argv[1]); TAG=int(sys.argv[2],0) if len(sys.argv)>2 else 5; L=3277; G=N//32; MX=int(os.environ.get('MAXN',N)); HB=MX*16384; SUM=MX*8192; C=isa.Code(os.environ.get('OBJECT','/srv/dev-bulk/builds/hy41/plain/engine_rows1/mod/vj_hy41_prefill_relay.hsaco')); u=np.uint32; old=np.seterr(over='ignore')
def mix(h,w): h=(h^w)*u(0xCC9E2D51); return h^h>>u(15)
def part(q,c):
    h=u(0x1B873593*(2*q+1)&0xffffffff)
    for i in range(4): h=mix(h,c[...,i] if not (q==3 and i==3) else u(0))
    h=h*u(0x85EBCA6B); h^=h>>u(13); h=h*u(0xC2B2AE35); return h^h>>u(16)
def pack(v,kind):                       # v f32[G][1536*32] of one half -> lines
    p=np.zeros((G,L*15),'f4'); p[:,:49152]=v; a=np.zeros((G*L,16),u); a[:,:15]=p.reshape(G*L,15).view(u); c=a.reshape(-1,4,4); w=part(0,c[:,0])^part(1,c[:,1])^part(2,c[:,2])^part(3,c[:,3])
    line=np.arange(G*L,dtype=u); a[:,15]=w^u(TAG*0x9E3779B1&0xffffffff)^(line*u(4)+u(kind+1))*u(0x2545F491); return a
r=np.random.default_rng(3); P=[r.normal(0,1,(G,2,49152)).astype('f4')*np.exp2(r.integers(-12,12,(G,2,49152))).astype('f4') for _ in range(3)]; M=[r.normal(0,1,(G,2,49152)).astype('f4') for _ in range(3)]; Y=[p+m for p,m in zip(P,M)]; S=(Y[0]+Y[1])+Y[2]; W=(G*L+15)//16
bad=0; ORDER='ORDER' in os.environ; ran=[]
if ORDER:                               # what each wave really runs, in its order: no load of any kind behind its first store to another card
    step=isa.Wave.step
    def noted(w):
        i=w.c.ins[w.i]
        if 'ops' not in w.__dict__: w.ops=[]; ran.append(w)
        w.ops.append((i.base,i.pc))
        if i.base=='s_memrealtime': w.ss(i.a[0],0,2); w.i+=1; return None      # the stepper has no clock; everything is there already, no wait runs long
        if i.base.startswith('s_load') and 'offset' in i.mods:                  # the stepper of d6476e8ccf61 forgets the constant next to a register offset; card.launch does not
            n=int(i.base.split('dword')[1].lstrip('x') or 1); q=(w.gs(i.a[1],2)+w.gs(i.a[2])+int(i.mods['offset'],0))&~3; b=w.mem.read(np.array([q],np.uint64),4*n)[0].view(u)
            for k in range(n): w.s[i.a[0][1]+k]=int(b[k])
            w.i+=1; return None
        return step(w)
    isa.Wave.step=noted; peer={i.pc for i in C.ins if i.base.startswith('global_store') and 'glc' in str(vars(i) if hasattr(i,'__dict__') else [getattr(i,k) for k in i.__slots__])}
    assert len(peer)==4,len(peer)
for c in range(3):
    for rx in (0,1):
        mem=[]; pos=0x100000000
        def put(a):
            global pos; q=pos; mem.append((q,a)); pos=(pos+a.nbytes+0x3fffff)&~0x1fffff; return q
        box=[np.zeros(HB,'u1') for _ in range(3)]; to=[np.full(HB,0xAA,'u1') for _ in range(3)]; h=c//2 if c!=1 else None
        def lay(b,off,lines): b[off:off+lines.nbytes]=lines.view('u1').ravel()
        if c!=1:
            o=2-c; lay(box[1],0,pack(Y[1][:,h],1)); lay(box[o],0,pack(Y[o][:,h],o)); lay(box[o],SUM,pack(S[:,1-h],o+3))
        else: lay(box[0],SUM,pack(S[:,0],3)); lay(box[2],SUM,pack(S[:,1],5))
        out=np.full(N*12288,0x55,'u1'); st=np.zeros(4096,'u1'); f=lambda a:np.ascontiguousarray(a).view('u1').ravel().copy()
        ka=struct.pack('<10Q4I',*[put(to[p]) if p!=c else 0 for p in range(3)],*[put(box[p]) if p!=c else 0 for p in range(3)],put(st),put(f(P[c])),put(f(M[c])),put(out),c,TAG,N,SUM)
        gx=(1 if rx and c!=1 else 2)*W
        if ORDER:
            m=isa.Memory(); [m.share(b,a) for b,a in mem]; ran.clear(); late=sent=0
            for g in range(gx): isa.run_group(C,'vj_hy41_pre_relay_'+('rx' if rx else 'tx'),(g,0,0),(64,1,1),(gx*64,1,1),ka,m)
            for w in ran:
                k=next((k for k,(_,pc) in enumerate(w.ops) if pc in peer),None)
                if k is not None: sent+=1; late+=any('load' in o or 'atomic' in o for o,_ in w.ops[k:])
            bad+=late; print(f'order: card {c} {"rx" if rx else "tx"}: {len(ran)} waves, {sent} send to a card, {late} load anything after it',flush=True); continue
        x=card.launch(C,'vj_hy41_pre_relay_'+('rx' if rx else 'tx'),ka,(gx*64,1,1),(64,1,1),mem,dry=False,threads=1,par=dict(dram=520.))
        want=[np.full(HB,0xAA,'u1') for _ in range(3)]; wo=np.full((G,2,49152*4),0x55,'u1'); sb=S.view('u1').reshape(G,2,-1)
        if rx: 
            for k in (0,1):
                if c==1 or k!=h: wo[:,k]=sb[:,k]
        elif c==1: lay(want[0],0,pack(Y[1][:,0],1)); lay(want[2],0,pack(Y[1][:,1],1))
        else: lay(want[2-c],0,pack(Y[c][:,1-h],c)); lay(want[2-c],SUM,pack(S[:,h],c+3)); lay(want[1],SUM,pack(S[:,h],c+3)); wo[:,h]=sb[:,h]
        d=[int((a!=b).sum()) for a,b in zip(to,want)]+[int((out!=wo.ravel()).sum()),int(st.any())]; bad+=sum(d)
        print(f'card {c} {"rx" if rx else "tx"}: {gx} groups, {x["us"]:.1f} us, wrong bytes to cards 0 1 2 / output / status: {d}',flush=True)
print('PASS' if not bad else 'FAIL','object at',N,'rows, tag',hex(TAG))
