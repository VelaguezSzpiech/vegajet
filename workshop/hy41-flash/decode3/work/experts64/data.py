# data.py   real expert choices (golden exact, long text, positions 0..1535) and MEASURED expert launches
import numpy as np, re, os
P='/srv/dev/projects/hy41-flash/prefill/work/cards/'; TSV='/srv/dev-bulk/builds/hy41/ref/golden/exact/'
CL=(8,4,2,1)
def ids(name='long'):
    f=f'/tmp/claude-1000/s/575465957431/scratchpad/{name}.npy'
    if os.path.exists(f): return np.load(f)
    q=[x.split() for x in open(TSV+name+'.experts.tsv').read().split('\n')[1:]]; a=np.array([x for x in q if len(x)==19],dtype=np.int32)   # the long file ends inside a line
    n=a[:,1].max()+1; r=np.full((n,41,16),-1,np.int32); r[a[:,1],a[:,0]-1]=a[:,3:]
    ok=(r[:,:,0]>=0).all(1); n=int(np.argmin(ok)) if not ok.all() else n; r=r[:n]; np.save(f,r); return r
def tiles(cnt,T16=False):
    """cnt[512] tokens per expert -> tiles per class (8,4,2,1); T16: (pairs, rest8, 4,2,1). As vj_plan_v2_count"""
    r=cnt&7; t8=cnt//8+(r>4); t4=((r==3)|(r==4)); t2=r==2; t1=r==1
    if not T16: return np.array([t8.sum(),t4.sum(),t2.sum(),t1.sum()])
    return np.array([(t8>>1).sum(),(t8&1).sum(),t4.sum(),t2.sum(),t1.sum()])
def counts(r,l,p,N): return np.bincount(r[p:p+N,l-1].ravel().astype(np.int64),minlength=512)
def gf(l): return 'iq2xxs' if l<=5 else 'iq2s' if l<=15 else 'iq3xxs' if l<=18 else 'iq3s' if l<=29 else 'iq4xs'
def uf(l): return 'iq3xxs' if l==15 else gf(l)
def df(l): return 'iq3xxs' if l<=7 else 'iq3s' if l<=18 else 'iq4xs'
BY=dict(iq2xxs=66,iq2s=82,iq3xxs=98,iq3s=110,iq4xs=136)
def b32():
    d={}
    for s in open(P+'v8-b32-speed.log'):
        m=re.match(r'MRI way=whole layer=(\d+) part=expert_(up|down) card=(\d) us=([\d.]+)',s)
        if m: d[(m[2],int(m[1]),int(m[3]))]=float(m[4])
    return d
# one-card launches, layer 30 (IQ4_XS), random input: (N, dir, T, tiles, us) card 0 / card 2
ONE=[(64,'up',8,69,346.8,346.9),(64,'up',4,100,253.1,251.4),(64,'up',2,76,175.0,174.4),(64,'up',1,99,201.6,199.2),
 (64,'down',8,69,146.9,149.1),(64,'down',4,100,131.2,131.9),(64,'down',2,76,87.0,87.3),(64,'down',1,99,103.9,102.6),
 (128,'up',8,201,742.1,737.6),(128,'up',4,132,325.7,328.2),(128,'up',2,60,132.2,130.6),(128,'up',1,104,206.3,205.6),
 (128,'down',8,201,431.0,428.4),(128,'down',4,132,188.6,186.1),(128,'down',2,60,71.0,70.7),(128,'down',1,104,111.6,110.6)]
