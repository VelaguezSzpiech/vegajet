"""real.py DUMP MODS[,NEWMOD..] LAYERS [seed]   the Engram block of the real launch list (HY41_DUMP), all three cards one after the other in ONE address space, exchange contents valid.
Simulated us per launch and card; NEWMOD: kernels of later folders win. Everything is written (dry=False), so product cells and mix reach the later launches."""
import glob, json, os, struct, sys
sys.path.insert(0,'/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
def load(mods):
    fn={}
    for m in mods:
        for f in sorted(glob.glob(m+'/*.hsaco')) if os.path.isdir(m) else [m]:
            c=isa.Code(f)
            for k in c.kd: fn[k]=c
    return fn
class Mem:
    def __init__(s,dump,seed=0):
        s.all=[];s.seg={};s.rng=np.random.default_rng(seed);s.runs=[]
        for l in open(dump):
            p=l.split()
            if p[0]=='MEM': s.all.append((int(p[2]),int(p[3])))
            else: s.runs.append((int(p[1]),int(p[2]),p[3],p[4],int(p[5]),int(p[6]),int(p[7]),bytes.fromhex(p[8])))
        s.all.sort(); s.st=np.array([a for a,_ in s.all],np.uint64)
    def owner(s,v):
        i=int(np.searchsorted(s.st,np.uint64(v),'right'))-1
        return s.all[i] if i>=0 and s.all[i][0]<=v<s.all[i][0]+s.all[i][1] else None
    def get(s,v):
        o=s.owner(v)
        if not o: return None
        a,n=o
        if a not in s.seg:
            n4=(n+4095)&~4095
            if n>1_000_000: s.seg[a]=(s.rng.integers(0,65536,n4//2,dtype=np.uint16)&0xbbff).view(np.uint8)    # weights: finite pairs of FP16, small enough for finite sums
            else: s.seg[a]=(s.rng.standard_normal(n4//4).astype(np.float32)).view(np.uint8)
        return a,s.seg[a]
    def view(s,v,n,t=np.uint32):
        a,b=s.get(v); return b[v-a:v-a+n].view(t)
    def launch(s,fn,r,par=None,name=None):
        c,l,k,w,gx,gy,block,ka=r; own={}
        for v in struct.unpack(f'<{len(ka)//8}Q',ka[:len(ka)//8*8]):
            o=s.get(v) if v>=1<<40 else None
            if o: own[o[0]]=o[1]
        f=card.launch(fn[name or k],name or k,ka,(gx*block,gy,1),(block,1,1),list(own.items()),threads=1,dry=False,par=par or (json.loads(os.environ['PAR']) if 'PAR' in os.environ else None))
        if f.get('warnings'): print('WARNING',k,f['warnings'])
        return f
def chk(x,y,z,tag):
    x,y,z=(a.astype(np.uint32) for a in(x,y,z)); r=lambda v,n:(v<<np.uint32(n))|(v>>np.uint32(32-n)); q=x^r(y,7)^r(z,13); return np.uint32(tag<<16)|((q^(q>>np.uint32(16)))&np.uint32(0xffff))
sys.path.insert(0,'/srv/dev-bulk/builds/hy41/decode3/w-en2/tools')
def peer_cells(m,rx,part,tag):
    v=part.reshape(3,1024); w=np.stack([v[0],v[1],v[2],chk(v[0],v[1],v[2],tag)],1); m.view(rx,16384)[:]=w.reshape(-1)
def block(m,fn,layer,cards=(0,1,2),only=None,names={},par=None,out=None):
    """the launches of this layer's Engram block; returns {card: [(kernel, us)]}"""
    from hy41_site_sim import lines
    res={c:[] for c in range(3)}; want=('close','engram','site'); L={}
    for c in range(3):
        r=[x for x in m.runs if x[0]==c]; i=next(i for i,x in enumerate(r) if x[1]==layer and 'engram_rows' in x[2]); b=[x for x in r if x[1]==layer and x[3]=='engram' or x[1]==layer and 'site_engram' in x[2]]
        if 'close' in r[i-1][2] or 'hc_site' in r[i-1][2]: b=[r[i-1]]+b+[r[i+3]]
        L[c]=b
    en2='site_en_kv' in ''.join(x[2] for x in L[0])
    for step in range(len(L[0])):
        for c in range(3):
            x=L[c][step]; k,ka=x[2],x[7]
            if step==0:
                q=[y for y in L[c] if y[2] in('vj_hy41_close_t','vj_hy41_hc_site') or 'site_engram' in y[2]][0][7]
                tx=struct.unpack_from('<7Q2I',q); st=m.view(tx[6],4); st[:]=0; me,tag=tx[7],tx[8]; pg=np.random.default_rng(100+layer).standard_normal((3,3072)).astype('<f4')
                P=struct.unpack_from('<Q',q,64)[0]; m.view(P,12288,np.float32)[:]=pg[me]
                ps=struct.unpack_from('<Q',q,88)[0]; m.view(ps,16,np.float32)[:]=[.9,.7,.6,.8]
                S=struct.unpack_from('<Q',q,72)[0]; m.view(S,49152,np.float32)[:]=np.random.default_rng(5).standard_normal(12288)
                for p in range(3):
                    if p!=me:
                        if en2: b=lines(pg[p],tag); m.view(tx[3+p]+16384,b.nbytes)[:]=b.reshape(-1)
                        else: peer_cells(m,tx[3+p],pg[p].view(np.uint32),tag)
            if only and k not in only: continue
            if os.environ.get('FAST') and 'site_en_kv' in k:          # product cells made here: the simulator needs half a minute a card for the product
                mk=next(y for y in L[c] if 'site_en_mix' in y[2])[7]; bx=struct.unpack_from('<3Q',mk); tg=struct.unpack_from('<I',mk,80)[0]; v=np.random.default_rng(77).standard_normal((3,5120)).astype('<f4').view(np.uint32)
                w=np.stack([v[0],v[1],v[2],chk(v[0],v[1],v[2],tg)],1).reshape(-1).view(np.uint8)
                for q in bx: m.view(q,w.nbytes,np.uint8)[:]=w
                continue
            if c not in cards and ('en_kv' not in k or os.environ.get('FAST')): continue
            nm=names.get(k); f=m.launch(fn,x,par,nm); res[c].append((nm or k,f['us']))
            s=m.view(tx[6],4) if step==0 else None
            if out is not None: out[(c,step)]=f
    for c in range(3):
        q=[y for y in L[c] if y[2] in('vj_hy41_close_t','vj_hy41_hc_site') or 'site_engram' in y[2]][0][7]; a=struct.unpack_from('<Q',q,48)[0]
        assert int(m.view(a,4)[0])==0,('status',c)
    return res
if __name__=='__main__':
    m=sys.argv[2].split(','); fn=load(m); print('simulator',card.version(),sys.argv[1],flush=True)
    for l in map(int,sys.argv[3].split(',')):
        M=Mem(sys.argv[1]); r=block(M,fn,l,tuple(map(int,(sys.argv[4] if len(sys.argv)>4 else '0,1,2').split(','))))
        for c,v in r.items():
            if v: print('layer',l,'card',c,' '.join(f'{k[8:]} {u:.2f}' for k,u in v),f'| sum {sum(u for _,u in v):.1f}',flush=True)
