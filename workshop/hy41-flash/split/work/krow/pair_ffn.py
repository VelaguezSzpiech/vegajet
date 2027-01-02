# pair_ffn.py   ffn_out of 4 rows as two groups of two rows a tile (timing only: both take the activations of rows 0 and 1), against one group of four
import sys,struct,os
sys.path.insert(0,'/srv/dev/projects/irongate/sim'); import card,isa,numpy as np
os.chdir('/srv/dev-bulk/builds/hy41/split9/krow'); mem=[]; p=None
for l in open('d4.txt'):
    q=l.split()
    if q[0]=='MEM': mem.append((int(q[2]),int(q[3])))
    elif q[3]=='vj_hy41_rows_lane8_k4' and not p: p=q
M='/srv/dev-bulk/builds/hy41/split9/engk/mod/'; ka=bytes.fromhex(p[8]); f='<7Q9I3I2I'
import glob; ONLY=('vj_hy41_rows_lane8_k4','vj_hy41_rows_lane8_k2')
code={}
for x in glob.glob(M+'*.hsaco'):
    c=isa.Code(x)
    for k in c.kd: code.setdefault(k,c)
own=sorted({m for q in struct.unpack('<7Q',ka[:56]) for m in mem if m[0]<=q<m[0]+m[1]})
def run(k,ka,g): return card.launch(code[k],k,ka,(g*512,1,1),(512,1,1),[(a,np.zeros((z+4095)&~4095,'u1')) for a,z in own],threads=1)['us']
w=struct.unpack('<3Q3QQ',ka[:56]); e,ys,fm,md=[list(struct.unpack_from('<3I',ka,56+12*i)) for i in range(4)]; ns,xs=struct.unpack_from('<2I',ka,104)
print('simulator',card.version(),'k4',run('vj_hy41_rows_lane8_k4',ka,48),'k2',run('vj_hy41_rows_lane8_k2',ka,48),flush=True)
k2=struct.pack('<7Q12I2I',w[0],w[0],0,w[3],w[3]+2*ys[0]*4,0,w[6],48,96,0,ys[0],ys[0],0,fm[0],fm[0],0,md[0],md[0],0,2,xs)
print('two groups of two rows',run('vj_hy41_rows_lane8_k2',k2,96))
