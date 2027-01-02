"""values.py  values of the attention core at 128 rows, window layer (22 heads) and sparse layer (11 heads, positions 1920..2047): today's kernel with other parts per row block (host number only), and lane pq's even form.
Synthetic cache and probabilities. Prints time, when 10/50/90/100 % of the groups have ended, bits against the first form."""
import os,sys,glob,struct; sys.path[:0]=['/srv/dev/projects/irongate/sim']
import numpy as np,card,isa
M='/srv/dev-bulk/builds/hy41/prefill/engine_v13/mod/'; CA=isa.Code(M+'vj_hy41_prefill_attn.hsaco'); CP=isa.Code(M+'vj_hy41_pq_cache.hsaco'); TL='/srv/dev-bulk/builds/hy41/decode3/verify/tlv'; N=128; G=4
os.environ['SIM_TL']=TL; os.environ['SIM_TLW']='0'
def go(sp,pos,nh,W,form):
    r=np.random.default_rng(5); rows=pos+N if sp else 1024; cache=r.normal(0,1,rows*576).astype('f2'); e=r.random((G*nh*W*64,32)).astype('f4'); f=r.random((G*nh*W,32)).astype('f4')*.01; qh=np.zeros(8,'f4')
    mem=[]; p=0x100000000
    def put(a):
        nonlocal p; q=p; mem.append((q,a.view('u1').ravel())); p=(p+a.nbytes+0x3fffff)&~0x1fffff; return q
    pc=put(cache); pe=put(e); pf=put(f); lat=np.zeros(G*nh*512*32,'f4'); pl=put(lat); ps=put(np.zeros(G*nh*512*24*32*2,'f4')); cnt=np.zeros(1<<16,'u4'); pn=put(cnt); pq=put(qh)
    for t in glob.glob(TL+'.*'): os.remove(t)
    if form=='even':
        last=pos+N-32; u=(last if sp else min(last,512))//32+1; R=G*nh*8; T=R*u; wk=min(960,T,R*22)
        ka=struct.pack('<10Q8I',pq,pc,pq,pe,pq,pf,pn,pl,ps,pn,pos,nh,W,sp,G,wk,u*wk//T+2,u); a=(CP,'vj_hy41_pq_values_'+('sparse' if sp else 'window'),ka,(wk*64,1,1),(64,1,1)); groups,wv=wk,1
    else:
        ck=-(-W//form); ka=struct.pack('<6Q6I',pc,pe,pf,pl,ps,pn,pos,nh,W,sp,form,ck); a=(CA,'vj_hy41_pre_values_v2',ka,(nh*2*256,G*ck,1),(256,1,1)); groups,wv=nh*2*G*ck,4
    x=card.launch(*a,mem,dry=False,threads=1,par=dict(dram=520.)); en={}
    for t in glob.glob(TL+'.*'):
        for l in open(t): b=l.split(); en[int(b[0])]=max(en.get(int(b[0]),0),float(b[3]))
        os.remove(t)
    v=np.sort(np.array(list(en.values())))/1725.; q=[v[min(len(v)-1,int(len(v)*z))] for z in (.1,.5,.9,.999)] if len(v) else []
    return lat.copy(),f'{"sparse" if sp else "window"} {form if form=="even" else f"{ck} parts of {form} waves"}: {x["us"]:.1f} us, {groups} groups of {wv}, waves/SIMD {x.get("waves_simd")}, groups ended at 10/50/90/100 % {" ".join(f"{z:.0f}" for z in q)}'
for sp,pos,nh,W,forms in ((0,5120,22,9,(5,9,3,2,'even')),(1,1920,11,32,(11,16,8,6,'even'))):
    ref=None
    for fm in forms:
        l,s=go(sp,pos,nh,W,fm); ref=l if ref is None else ref; print(s,f'relative difference {np.linalg.norm(l-ref)/np.linalg.norm(ref):.1e}',flush=True)
