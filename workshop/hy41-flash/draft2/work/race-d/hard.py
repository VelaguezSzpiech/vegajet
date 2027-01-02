"""hard.py OLD MODDIR CASES [time]   kind:pos:mode,...   vj_hy41_lin_query against vj_hy41_core2_win/spr, every buffer of the launch bit by bit.
modes: n normal numbers; d subnormal; z zeros; l large; t ties (few equal values everywhere); m all of them mixed; trailing s: with the screen buffer; positions >= 2048 of a sparse layer: 512 chosen pools.
time: only the simulated times (dry runs)."""
import sys; from core import *
ROW=4608; FAR=0x600000000000
def half(rng,n,mode):
    r=rng.integers(0,65536,n,dtype=np.uint16)
    if mode=='d': return (r&0x83ff)
    if mode=='z': return (r&0x8000)
    if mode in 'lL': return (r&0x83ff)|0x7800                       # 32768 to 65504, finite
    if mode=='t': return np.array([0x3c00,0xbc00,0x3800,0x0000],np.uint16)[r&3]
    if mode in 'mM': return np.where(r%5==0,r&0x83ff,np.where(r%5==1,r&0x8000,np.where(r%5==2,(r&0x83ff)|0x7800,r&0xbfff))).astype(np.uint16)
    return r&0xbfff
def full(rng,n,mode):
    x=rng.standard_normal(n).astype(np.float32); r=rng.integers(0,5,n)
    if mode=='d': return (x*np.float32(1e-39)).astype(np.float32)
    if mode=='z': return np.where(r&1,np.float32(0),np.float32(-0.0))
    if mode=='L': return x*np.float32(1e-3)                      # with cache values up to 65504: large values, scores that stay finite
    if mode=='M': return np.where(r==0,x*np.float32(1e-39),np.where(r==1,np.float32(0),np.where(r==2,x*np.float32(1e-3),x*np.float32(1e-2)))).astype(np.float32)
    if mode=='l': return x*np.float32(1e4)
    if mode=='t': return np.array([1,-1,.5,0,1],np.float32)[r]
    if mode=='m': return np.where(r==0,x*np.float32(1e-39),np.where(r==1,np.float32(0),np.where(r==2,x*np.float32(1e4),x))).astype(np.float32)
    return x
def setup(kind,pos,mode,scr,seed):
    rng=np.random.default_rng(seed); c,p=pick(kind); ka,g,r,s,core=move(bytes.fromhex(p[8]),min(pos,2047)); ka=bytearray(ka); far=kind=='sparse' and pos>=2048; extra=[]
    if kind=='window' or not far: ka,g,r,s,core=move(bytes(ka),pos); ka=bytearray(ka)
    if far:
        n=2045+pos%4; blocks=(n+15)//16; ch,=struct.unpack_from('<I',ka,84); struct.pack_into('<7I',ka,64,0,n,blocks,4,(blocks+3)//4,ch,((blocks+3)//4)*ch); r,s,core=(blocks+3)//4,4,((blocks+3)//4)*ch
        store,=struct.unpack_from('<I',ka,92); tiles,=struct.unpack_from('<I',ka,120); g=core+store+tiles; struct.pack_into('<I',ka,200,pos)
        pools=pos//4+1; cache=half(rng,pools*ROW//2,mode).view(np.uint8); sel=np.sort(rng.choice(pools-1,511,replace=False)).astype(np.uint32); sel=np.append(sel,np.uint32(pools-1))
        old,=struct.unpack_from('<Q',ka,8); struct.pack_into('<Q',ka,8,FAR); struct.pack_into('<Q',ka,32,FAR+(1<<32)); extra+=[(FAR,cache),(FAR+(1<<32),np.resize(sel,1024).view(np.uint8))]
    if struct.unpack_from('<Q',ka,184)[0]: struct.pack_into('<Q',ka,184,FAR+(2<<32)); extra.append((FAR+(2<<32),np.zeros(1<<24,np.uint8)))
    if scr: struct.pack_into('<Q',ka,192,FAR+(3<<32)); extra.append((FAR+(3<<32),np.zeros(1<<23,np.uint8)))
    base=[]
    halves=[struct.unpack_from('<Q',ka,o)[0] for o in (8,176)]                 # cache and raw ring are 16-bit floats, everything else is 32-bit
    for a,x in segs(bytes(ka)):
        base.append((a,(half(rng,len(x)//2,mode).view(np.uint8) if any(a<=h<a+len(x) for h in halves) else full(rng,len(x)//4,mode).view(np.uint8)).copy()))
    done,=struct.unpack_from('<Q',ka,48)
    for a,x in base:
        if a<=done<a+len(x): x[done-a:done-a+64]=0
    return bytes(ka),g,r,s,base+[(a,x.copy()) for a,x in extra]
old=code(sys.argv[1],'vj_hy41_lin_query'); dry=len(sys.argv)>4; bad=0; print('simulator',card.version(),flush=True)
for i,cs in enumerate(sys.argv[3].split(',')):
    kind,pos,mode=cs.split(':'); scr=mode.endswith('s') and len(mode)>1; pos=int(pos); nk='vj_hy41_core2_'+('spr' if kind=='sparse' else 'win'); new=code(sys.argv[2],nk)
    ka,g,r,s,base=setup(kind,pos,mode[0],scr,pos*7+ord(mode[0])); out=[]
    for co,k in ((old,'vj_hy41_lin_query'),(new,nk)):
        m=[(a,x.copy()) for a,x in base]; f=card.launch(co,k,ka,(g*256,1,1),(256,1,1),m,threads=1,dry=dry); out.append((f['us'],m))
    info=f'{cs}: groups {g} rows {r} sub {s} sel {struct.unpack_from("<Q",ka,32)[0]!=0} {out[0][0]:.2f} -> {out[1][0]:.2f} us'
    if dry: print(info,flush=True); continue
    diff=sum(int((x!=y).sum()) for (_,x),(_,y) in zip(out[0][1],out[1][1])); wrote=sum(int((x!=y).sum()) for (_,x),(_,y) in zip(base,out[0][1]))
    lat,=struct.unpack_from('<Q',ka,24); nh,=struct.unpack_from('<I',ka,56); L=[float(np.isfinite(x[lat-a:lat-a+nh*2048].view(np.float32)).mean()) for a,x in out[0][1] if a<=lat<a+len(x)]
    bad+=diff!=0 or not wrote; print(f'{info}, bytes written {wrote}, differ {diff}, finite {L[0]:.2f}',flush=True)
print('PASS' if not bad else 'FAIL')
