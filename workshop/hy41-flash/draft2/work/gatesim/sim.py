#!/usr/bin/env python3
"""sim.py   gate and input products (3072 columns, 4 waves a tile): one weight read for k rows (rows_q8s4_k*) against k single launches. ESTIMATE, simulator."""
import sys, struct; sys.path.insert(0,'/srv/dev/projects/irongate/sim')
import numpy as np, card, isa, glob
B='/srv/dev-bulk/builds/hy41/ffn/rows/mod/'; rng=np.random.default_rng(1); R=0x100000000000
def run(k,T,gap=0):
    n=f'vj_hy41_rows_q8s4_k{k}'; c=isa.Code(f'{B}rows_k{k}.hsaco')
    w=rng.integers(0,255,T*48*4352+4096,dtype=np.uint8); x=rng.standard_normal(4*3072+64).astype(np.float32).view(np.uint8).copy(); y=np.zeros(4*8192*4,np.uint8)
    a=struct.pack('<4Q4QQ4I4I6I',R,0,0,0,R*2,0,0,0,R*3,T,T,T,T,8192,0,0,0,1,48,12,0,3072,0)
    r=card.launch(c,n,a,(T*256,1,1),(256,1,1),[(R,w),(R*2,y),(R*3,x)],threads=4); return r['us'],r.get('dram_b',0)/1e6
print('simulator',open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12])
for T in (44,88):
    for k in (1,2,3,4):
        u,b=run(k,T); print(f'T={T} k={k}: {u:6.2f} us, {b:.2f} MB, per row {u/k:.2f}',flush=True)
