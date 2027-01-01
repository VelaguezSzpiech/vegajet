"""core.py MOD[,NEWMOD:KERNEL..] KIND POSES [WHATIF]   the attention core of the real list (window 30x / sparse 12x) moved to other positions as beside_plan does it (up to 2047); q8s_one too: KIND out / out8"""
import os, struct, sys, glob
sys.path.insert(0,'/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
DUMP='/srv/dev-bulk/builds/hy41/draft2/trips/dump.txt'
mem=[];runs={}
for s in open(DUMP):
    p=s.split()
    if p[1]!='0': continue
    if p[0]=='MEM': mem.append((int(p[2]),int(p[3])))
    else: runs.setdefault(p[3]+':'+p[5],[0,p])[0]+=1
mem.sort(); st=np.array([m[0] for m in mem],np.uint64)
def owner(v):
    i=int(np.searchsorted(st,np.uint64(v),'right'))-1
    return mem[i] if i>=0 and mem[i][0]<=v<mem[i][0]+mem[i][1] else None
def move(ka,pos,sub=0):
    ka=bytearray(ka); nh,sparse=struct.unpack_from('<2I',ka,56)
    first=pos+1-512 if not sparse and pos>=512 else 0; n=pos+1-first; blocks=(n+15)//16; chunks=(nh+3)//4
    if not sub:
        sub=1
        while sub<4 and ((blocks+sub-1)//sub)*chunks>100: sub*=2
    while (blocks+sub-1)//sub>32: sub*=2
    rows=(blocks+sub-1)//sub; struct.pack_into('<8I',ka,56,nh,sparse,first,n,blocks,sub,rows,chunks); core=rows*chunks; struct.pack_into('<I',ka,88,core)
    store,=struct.unpack_from('<I',ka,92); tiles,=struct.unpack_from('<I',ka,120); struct.pack_into('<I',ka,200,pos); return bytes(ka),core+store+tiles,rows,sub,core
def pick(kind):
    out=[]
    for k,(c,p) in runs.items():
        if kind in('window','sparse') and p[3] in('vj_hy41_lin_query','vj_hy41_lin_beside') and struct.unpack_from('<I',bytes.fromhex(p[8]),60)[0]==(kind=='sparse'): out.append((c,p))
        if kind=='out' and p[3]=='vj_hy41_q8s_one_l16' or kind=='out8' and p[3]=='vj_hy41_q8s_one_l8' and p[5]=='48' and c==12: out.append((c,p))
    return max(out,key=lambda z:z[0])
def segs(ka,zero=False,rng=None):
    own=sorted({owner(v) for v in struct.unpack(f'<{len(ka)//8}Q',ka[:len(ka)//8*8])}-{None}); return [(a,np.zeros((n+4095)&~4095,np.uint8) if rng is None else fill(rng,(n+4095)&~4095)) for a,n in own]
def fill(rng,n):
    if n>100000: return (rng.integers(0,65536,n//2,dtype=np.uint16)&0xbfff).view(np.uint8)
    return rng.standard_normal(n//4).astype(np.float32).view(np.uint8)
def code(m,k):
    if m.endswith('.hsaco'): return isa.Code(m)
    for f in glob.glob(m+'/*.hsaco'):
        c=isa.Code(f)
        if k in c.kd: return c
K=[('base',{}),('memory x10',{'dram':5600.}),('level2 x10',{'l2':12000.}),('latency low',{'lat_dram':60,'lat_l2':50,'lat_l1':40}),('local free',{'lds_gap':0,'lat_lds':4}),('arith half',{'valu_cost':.5,'valu_gap':0}),('mem+lat',{'dram':5600.,'lat_dram':60,'lat_l2':50,'lat_l1':40})]
if __name__=='__main__':
    m,_,over=sys.argv[1].partition(':'); print('simulator',card.version(),flush=True)
    for kind in sys.argv[2].split(','):
        c,p=pick(kind); k=over or ('vj_hy41_lin_query' if kind in('window','sparse') else p[3]); co=code(m,k); gy,block=int(p[6]),int(p[7])
        for pos in [int(x) for x in sys.argv[3].split(',')] if kind in('window','sparse') else [0]:
            ka=bytes.fromhex(p[8]); g=int(p[5]); info=''
            if kind in('window','sparse'): ka,g,r,s,core=move(ka,pos,int(os.environ.get('SUB','0'))); info=f'rows {r} sub {s} core {core}'
            sg=segs(ka); res=[]
            for n,par in K[:None if len(sys.argv)>4 else 1]: f=card.launch(co,k,ka,(g*block,gy,1),(block,1,1),sg,threads=1,par=par); res.append(f'{n} {f["us"]:.2f}'+(f' dram {f["dram_bytes"]/1e6:.1f}MB' if n=='base' and 'dram_bytes' in f else ''))
            print(f'{k} {kind} x{c} pos {pos} grid {g} {info}: ',' | '.join(res),flush=True)
