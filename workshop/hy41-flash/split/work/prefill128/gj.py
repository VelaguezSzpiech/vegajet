# gj.py MODULE SHAPE:CHUNK[+SHAPE:CHUNK...] ...   joined launch of the new kernel (vj_hy41_pre_diag); shapes of g.py that have the same x
import sys,struct; a0=sys.argv; from g import *
def go(mod,spec):
    lds=os.environ.get('LDS')=='1'
    outs=[]; cols=mats=None
    for part in spec.split('+'):
        nm,ch=part.split(':'); W,c,_,m,fl=S[nm]; assert cols in (None,c) and mats in (None,m); cols,mats=c,m
        for (t,rows,_x),f in zip(W,fl):
            F=nm=='router'; st=cols*4 if F else (cols+cols//16+63)//64*64
            if F: M=f32(t,rows,cols); raw=M.copy().view('u1').reshape(rows,-1); D=M.astype('f8')[None]
            else:
                raw=q8(t,rows,cols,mats=mats); D=(raw[:,:cols].view('i1').astype('f8').reshape(-1,cols//32,32)*np.ascontiguousarray(raw[:,cols:]).view('f2').astype('f8')[:,:,None]).reshape(mats,rows,cols); raw=np.pad(raw,((0,0),(0,st-raw.shape[1])))
            outs.append(dict(nm=t,rows=rows,fl=f,ch=int(ch),st=st,kind=0 if F else 1,raw=raw,D=D,yr=576 if nm=='k_b' else rows))
    G4=N//32*mats; xc=256 if 'k_b' in spec else cols; x=np.random.default_rng(3).normal(0,.5,(G4,xc,32)).astype('f4'); mem=[]; p=0x100000000
    def put(a):
        nonlocal p; q=p; mem.append((q,a)); p=(p+a.nbytes+0x1fffff)&~0x1fffff; return q
    K=[-(-cols//o['ch']) for o in outs]; gx=sum(o['rows']//64*G4*(12 if lds else k) for o,k in zip(outs,K)); part=sum(o['rows']*G4*k*128 for o,k in zip(outs,K)); cnt=np.zeros(sum(o['rows']//64 for o in outs)*G4*4,'u1')
    px=put(x.view('u1').ravel()); ps=put(np.zeros(part,'u1')); pc=put(cnt); z=lambda v:(list(v)+[0]*4)[:4]
    for o in outs: o['y']=np.zeros(G4*o['yr']*128,'u1'); o['pw']=put(np.ascontiguousarray(o['raw']).ravel()); o['py']=put(o['y'])
    ka=struct.pack('<11Q24I6I',px,ps,pc,*z(o['pw'] for o in outs),*z(o['py'] for o in outs),*[v for k in ('rows','yr','fl','ch','st','kind') for v in z(o[k] for o in outs)],cols,xc,G4,mats,len(outs),0)
    r=card.launch(isa.Code(B+f'split9/p128/{mod}.hsaco'),'vj_hy41_pre_diag_lds' if lds else 'vj_hy41_pre_diag',ka,(gx*64,1,1),(768 if lds else 64,1,1),mem,dry=False,threads=1,par=PAR); err=[]
    for o in outs:
        v=o['y'].view('f4'); v=v.reshape(G4,32,o['yr']) if o['fl'] else v.reshape(G4,o['yr'],32).transpose(0,2,1); e=0
        for q in (0,G4-1): t=o['D'][q%mats]@x[q][:cols].astype('f8'); e=max(e,float(np.linalg.norm(v[q][:,:o['rows']].T-t)/np.linalg.norm(t)))
        err.append(f'{e:.1e}')
    full=sum(o['rows'] for o in outs)*cols*mats*N/(3840*1725)
    print(f'{mod}{" LDS" if lds else ""} {spec:34} waves {gx:5} us {r["us"]:7.1f} ({full/r["us"]:.0%} of full arithmetic) relL2 {" ".join(err)} zero {int(not cnt.any())} alu {r["alu"]/1e6:.1f} l2 {r["l2_b"]/1e6:.0f} MB dram {r["dram_b"]/1e6:.0f} waves/SIMD {r["waves_simd"]}',flush=True)
if __name__=='__main__':
    for s in a0[2:]: go(a0[1],s)
