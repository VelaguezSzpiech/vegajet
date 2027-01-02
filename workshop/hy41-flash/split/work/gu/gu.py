# gu.py MODULE KERNEL KS [GROUPS*K THREADS]   expert gate/up of k rows, layer 36 (IQ4_XS) or F=21/22/18/16: us, bits against today's kernel (gbase), counters. ROUTE=same|mix|shN as in dt/new.py. WHY=1: limits taken away one at a time, group ends.
import os,sys,struct,subprocess,pickle,time; sys.path[:0]=['/srv/dev/projects/irongate/sim','/srv/dev-bulk/builds/hy41/split9/wk/tools']
import numpy as np,card,isa,hy41_down_sim as sim
B='/srv/dev-bulk/builds/hy41/'; O=B+'split9/gu/'; f=int(os.environ.get('F','23')); layer={23:36,21:24,22:10,18:17,16:3}[f]; R=os.environ.get('ROUTE','')
mod,name,ks=sys.argv[1],sys.argv[2],list(map(int,sys.argv[3].split(',')))
def load():
    with open(B+f'ffn/rows/gu{layer}.bin','rb') as h:
        _,l,bb,n=struct.unpack('<4sIII',h.read(16)); names=[struct.unpack('<16sQ',h.read(24)) for _ in range(n)]; d={s.rstrip(b'\0'):h.read(z) for s,z in names}
    ex=np.frombuffer(d[b'experts'],'u4'); p=subprocess.check_output([B+'astra3/gpack',str(f),str(bb)],input=d[b'raw'])
    return ex,np.frombuffer(d[b'ids'],'u4').reshape(4,16),np.frombuffer(p,'u1').reshape(len(ex),-1),np.frombuffer(d[b'raw'],'u1')
ex,ids,w,raw=load(); g=np.random.default_rng(layer)
u=g.normal(0,.35,(4,1536)).astype('f4'); wt=g.uniform(.01,.3,(4,16)).astype('f4')
if R:
    r=np.random.default_rng(7)
    if R[:2]=='sh':
        n=len(ex); more=np.setdiff1d(np.arange(512),ex)[::7][:64-n].astype('u4'); e=np.concatenate([ex,more]); src=np.arange(64)%n; o=np.argsort(e); ex=e[o]; w=w[src[o]]; m=int(R[2:]); p=r.permutation(ex)
        ids=np.array([r.permutation(np.concatenate([p[:m],p[m+q*(16-m):m+(q+1)*(16-m)]])) for q in range(4)],'u4')
    else: ids=np.array([r.permutation(ex[:16]) if R=='same' else r.choice(ex,16,replace=False) for _ in range(4)],'u4')
def ka(k):
    for l in open(B+f'split9/krow/e{k}.txt'):
        a=l.split()
        if a[0]!='MEM' and a[2]==str(layer) and 'gu_s64_rows' in a[3]: return list(struct.unpack('<9Q2If3I',bytes.fromhex(a[8])))
def run(code,name,k,groups,threads,abi=None,par=None,save=None):
    a=ka(k); stride=a[9]; lst,c=sim.dr_list(ids,k); z=lambda n,v=0:np.full(n,v,'u1'); sync=z(8192); x=z(k*32768,0xfe); b=z(k*64,0x5a); part=z(1572864)
    if groups: a[13]=groups
    if abi: a[14]=abi
    mem=[(p,q) for p,q in zip(a[:9],[None,lst.view('u1'),u[:k].copy().view('u1').ravel(),wt[:k].copy().view('u1').ravel(),part,sync,None,x,b]) if q is not None]+[(a[0]+int(e)*stride,v) for e,v in zip(ex,w)]
    r=card.launch(code,name,struct.pack('<9Q2If3I',*a),(a[13]*threads,1,1),(threads,1,1),mem,dry=False,threads=1,par=dict(par or {},dram=(par or {}).get('dram',520.)),save=save)
    left=int(sync[:2304].any())+int(sync[4352:].any()); return r,x.tobytes()+b.tobytes(),c,left
V=[('as is',{}),('no arithmetic',dict(valu_cost=.01)),('arithmetic half',dict(valu_cost=.53)),('no latency',dict(lat_l1=4,lat_l2=4,lat_dram=4,lat_lds=4,lat_sm=4,lat_sm_miss=4)),('scalar latency none',dict(lat_sm=4,lat_sm_miss=4)),('scalar latency x2.5',dict(lat_sm=112,lat_sm_miss=475)),('memory without limit',dict(dram=1e7,l2=1e7)),('dram 450',dict(dram=450.)),
   ('address unit free',dict(ta=.1,l1=1e6)),('local memory free',dict(lat_lds=4,lds_gap=0.)),('launch and group start free',dict(launch=0,group=0,group_wave=0))]
def why(t):
    s=card.Stored(t); b=None; q=dict(dram=520.)
    for n,v in V:
        r=s.play([dict(q,**v)],1)[0]; b=b or r; print(f'     {n:28}{r["us"]:7.2f} {r["us"]-b["us"]:+.2f}',flush=True)
    os.environ['SIM_TL']=t+'.tl'; s.play([q]); del os.environ['SIM_TL']; import glob; fn=glob.glob(t+'.tl.*')[0]; first={}; last={}
    for l in open(fn): i,pc,a0,e=l.split(); i=int(i); first.setdefault(i,float(a0)); last[i]=max(last.get(i,0),float(e))
    os.remove(fn); n=len(last); st=sorted(first.values()); en=sorted(last.values()); Q=(.01,.1,.25,.5,.75,.9,.99,1)
    print('     groups start us at',[round(st[min(n-1,int(q*n))]/1725,1) for q in Q],'end',[round(en[min(n-1,int(q*n))]/1725,1) for q in Q],'of',n)
if __name__=='__main__':
    M=(B+f'split9/engrt/mod/vj_hy41_gu_s64_rows_{f}_o.hsaco',f'vj_hy41_gu_s64_rows_{f}_o'); base=mod=='base'; print(card.version(),f,R or 'recorded',mod,flush=True)
    code=isa.Code(M[0] if base else mod); nm=M[1] if base else name; G=int(sys.argv[4]) if len(sys.argv)>4 else 0; T=int(sys.argv[5]) if len(sys.argv)>5 else 128; abi=int(os.environ.get('ABI','0'),0)
    for k in ks:
        c=O+f'old{f}-{k}{R}.pkl'; t=O+f'tr-{f}-{k}-{"base" if base else os.path.basename(mod)}' if os.environ.get('WHY') else None
        if base or not os.path.exists(c): r0,y0,cnt,left=run(isa.Code(M[0]),M[1],k,0,128,save=t if base else None); assert not left; pickle.dump((r0,y0),open(c,'wb'))
        else: r0,y0=pickle.load(open(c,'rb'))
        if base: r=r0; s=''
        else: r,y,cnt,left=run(code,nm,k,abs(G)*(k if G>0 else 1),T,abi,save=t); s=f'bits differ {int((np.frombuffer(y,"u4")!=np.frombuffer(y0,"u4")).sum())} counters left {left} new/old {r["us"]/r0["us"]:.3f}'
        print(f'k{k} {cnt} old {r0["us"]:.2f} us {r["us"]:.2f} {s}',{q:(round(v/1e6,2) if v>1e5 else round(v,2)) for q,v in r.items() if q in card.OUT and q!='us'},flush=True)
        if t: why(t); os.remove(t)
