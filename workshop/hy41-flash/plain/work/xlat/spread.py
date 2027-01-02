"""spread.py CARD LAYER WHAT..   order of the card-memory reads of a real launch: rate, evenness of the channels per microsecond, blocks of 2 MiB, 64 KB, 4 KB per unit and in all. Times are SIMULATED, addresses from the real list"""
import os,sys,struct,bisect,collections
P='/srv/dev-bulk/builds/hy41/plain/xlat/'; sys.path.insert(0,P+'sim'); os.environ['SIM_NOPAUSE']='1'
import numpy as np,card,isa
M='/srv/dev-bulk/builds/hy41/draft2/eng17/mod/'
c,l=sys.argv[1],sys.argv[2]; want=sys.argv[3:]
mem=[];R=[]
for s in open(P+'t8.dump'):
    p=s.split()
    if p[1]!=c: continue
    if p[0]=='MEM': mem.append((int(p[2]),int(p[3])))
    elif p[2]==l: R.append(p)
mem.sort(); K={}
import glob
def find(k):
    for f in sorted(glob.glob(M+'*.hsaco')):
        if (k+'.kd').encode() not in open(f,'rb').read(): continue
        try: q=isa.Code(f)
        except Exception: continue
        for n in q.kd: K.setdefault(n,(f,q))
        if k in q.kd: return K[k]
rng=np.random.default_rng(int(l)); seen=set()
for p in R:
    if p[4] not in want: continue
    k=p[3]; f,q=K.get(k) or find(k); ka=bytes.fromhex(p[8]); segs=[]; ids=np.sort(rng.choice(512,16,replace=False)).astype('<u4')
    exp=k.startswith(('vj_hy41_gu','vj_hy41_down')); v=struct.unpack_from('<%dQ'%(len(ka)//8),ka); used=set(); first=True
    for x in v:
        i=bisect.bisect_right(mem,(x,1<<62))-1
        if i<0 or x>=sum(mem[i]) or i in used: continue
        used.add(i); a,n=mem[i]
        if n>120e6:
            st=struct.unpack_from('<I',ka,48 if '_gu_' in k else 56)[0] if '_gu_' in k else n//512
            for e in ids:
                d=rng.integers(0,256,st,dtype=np.uint8); d[1::2]&=0xBB; segs.append((a+int(e)*st,d))
        else: segs.append((a,np.zeros(n,np.uint8)))
    if exp: # the list of the experts
        at=v[1]
        for j,(a,d) in enumerate(segs):
            if a<=at<a+len(d): d[at-a:at-a+64]=ids.view('u1')
    out=P+'d.bin'; os.environ['SIM_DRAM']=out; g,b=int(p[5]),int(p[7])
    r=card.launch(q,k,ka,(g*b,1,1),(b,1,1),segs,threads=1,dry=False)
    w=np.fromfile(out,'<u8').reshape(-1,4); w=w[np.argsort(w[:,0],kind='stable')]; t=w[:,0]/1725.; ln=w[:,2]; cu=w[:,3]>>32
    big=max(((a,len(d)) for a,d in segs),key=lambda z:z[1])
    print(f'\n{p[4]} {k[8:]} layer {l} card {c}: {r["us"]:.2f} us simulated, {len(w)*64/1e6:.2f} MB from card memory; blocks touched: 2 MiB {len(np.unique(ln>>15))}, 64 KB {len(np.unique(ln>>10))}, 4 KB {len(np.unique(ln>>6))}')
    pc=[[len(np.unique(ln[cu==u]>>s)) for u in range(60)] for s in(15,10,6)]; print('   a unit touches in the median / at most: 2 MiB %d / %d, 64 KB %d / %d, 4 KB %d / %d'%sum(((int(np.median(z)),max(z)) for z in pc),()))
    def even(x,sh,ha):
        y=x>>np.uint64(sh)
        if ha: y=y^(y>>np.uint64(5))^(y>>np.uint64(10))^(y>>np.uint64(15))
        h=np.bincount((y%np.uint64(32)).astype(int),minlength=32); return h.mean()/h.max()
    tt=w[:,1]/1725.; e=t.max()
    for a,b_ in((0,1),(1,2),(2,3),(3,5),(5,.5*e),(.5*e,.75*e),(.75*e,e+1)):
        z=(tt>=a)&(tt<b_); x=ln[z]
        if len(x)<200 or b_<=a: continue
        # evenness inside windows of 0.25 us, weighted by lines
        def win(sh,ha):
            o=[];n=[]
            for q0 in np.arange(a,b_,.25):
                y=ln[(tt>=q0)&(tt<q0+.25)]
                if len(y)>=320: o.append(even(y,sh,ha)*len(y)); n.append(len(y))
            return 100*sum(o)/sum(n) if n else float('nan')
        rnd=np.random.default_rng(1).integers(0,1<<40,len(x)//max(1,int((b_-a)*4)),dtype=np.uint64)
        print(f'   asked {a:4.1f} to {b_:4.1f} us: {len(x)*64/(min(b_,e)-a)/1e3:5.0f} GB/s asked, 2 MiB blocks {len(np.unique(x>>np.uint64(15))):3d}; evenness %, 32 channels, windows of 0.25 us: 4 KB mixed {win(6,1):3.0f}, 4 KB plain {win(6,0):3.0f}, 256 B plain {win(2,0):3.0f}, 256 B mixed {win(2,1):3.0f}, random order {100*even(rnd,6,0):3.0f}')
