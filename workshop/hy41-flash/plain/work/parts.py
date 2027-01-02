"""parts.py [WHATIF]  head, argmax, dense of layer 0, site_head at the addresses of the real list, zero memory except where noted; card 0"""
import os,struct,sys,glob
sys.path.insert(0,'/srv/dev/projects/irongate/sim'); os.environ['SIM_NOPAUSE']='1'
import numpy as np,card,isa
MOD='/srv/dev-bulk/builds/hy41/draft2/eng14/mod'; mem=[];runs=[]
for s in open('/srv/dev-bulk/builds/hy41/plain/skew/dump.txt'):
    p=s.split()
    if p[1]!='0': continue
    if p[0]=='MEM': mem.append((int(p[2]),int(p[3])))
    elif p[4]!='site' and (p[2]=='42' or (p[2]=='0' and p[4]=='dense')): runs.append(p)
mem.sort(); st=np.array([m[0] for m in mem],np.uint64)
def owner(v):
    i=int(np.searchsorted(st,np.uint64(v),'right'))-1
    return mem[i] if i>=0 and mem[i][0]<=v<mem[i][0]+mem[i][1] else None
C={}
for f in glob.glob(MOD+'/*.hsaco'):
    c=isa.Code(f)
    for k in c.kd: C.setdefault(k,c)
K=[('base',{}),('memory x10',{'dram':5600.}),('level2 x10',{'l2':12000.}),('latency low',{'lat_dram':60,'lat_l2':50,'lat_l1':40}),('local free',{'lds_gap':0,'lat_lds':4}),('arith half',{'valu_cost':.5,'valu_gap':0})]
print('simulator',card.version(),flush=True)
for p in runs:
    k=p[3]
    if k in('vj_hy41_head_pick',): continue                      # its time depends on the contents: own test
    ka=bytes.fromhex(p[8]); g,gy,b=int(p[5]),int(p[6]),int(p[7])
    own=sorted({owner(v) for v in struct.unpack(f'<{len(ka)//8}Q',ka[:len(ka)//8*8])}-{None}); r=[]
    for n,par in K[:None if len(sys.argv)>1 else 1]:
        sg=[(a,np.zeros((n_+4095)&~4095,np.uint8)) for a,n_ in own]
        try: f=card.launch(C[k],k,ka,(g*b,gy,1),(b,1,1),sg,threads=1,par=par); r.append(f"{n} {f['us']:.1f}"+(' '+str({q:f[q] for q in f if any(z in q for z in ('byte','miss','dram','busy'))})[:260] if n=='base' else ''))
        except Exception as e: r.append(f'{n} {type(e).__name__} {str(e)[:120]}'); break
    print(k,'grid',g,'x',b,[round(n_/1e6,2) for _,n_ in own],' | '.join(r),flush=True)
