#!/usr/bin/env python3
"""cost.py LIST MODS LAYERS [close=KERNEL]   us of the five Engram launches of a merged pass (rowdump list, card 0), one after the other on one memory; peers' cells valid for every row."""
import sys, struct, os
sys.path.insert(0,'/srv/dev/projects/hy41-flash/decode3/work/en2new')
from real import *
lst,mods=sys.argv[1:3]; fn=load(mods.split(',')); par=json.loads(os.environ.get('PAR','{"dram":520.0}')); print('simulator',card.version(),lst,flush=True)
PEER={'vj_hy41_rk_hc_site':'vj_hy41_rkt_close','vj_hy41_hc_site':'vj_hy41_close_t'}
for l in map(int,sys.argv[3].split(',')):
    m=Mem(lst); R=m.runs; i=next(i for i,x in enumerate(R) if x[1]==l and 'engram_rows' in x[2]); L=R[i-1:i+4]
    cl=L[0]; q=struct.unpack_from('<7Q2I',cl[7]); me,tag=q[7],q[8]; k=cl[4]; step=struct.unpack_from('<10I',cl[7],len(cl[7])-48) if k>1 else [0]*10
    for c in range(3):
        if c!=me: m.all.append((q[c],1<<18))
    m.all.sort(); m.st=np.array([a for a,_ in m.all],np.uint64); m.view(q[6],4)[:]=0; rg=np.random.default_rng(3)
    for c in range(3):
        if c!=me:
            for r in range(k): peer_cells(m,q[3+c]+r*step[3+c],rg.standard_normal(3072).astype('<f4').view(np.uint32),tag)
    o=[]
    for n,x in enumerate(L):
        for name in ([x[2],PEER[x[2]]] if n==0 and PEER.get(x[2]) in fn else [x[2]]):
            m.view(q[6],4)[:]=0; u=m.launch(fn,x,par,name)['us']; assert not int(m.view(q[6],4)[0]),name; o.append(f'{name[8:]} {u:.2f}')
    print('rows',k,'layer',l,' | '.join(o),flush=True)
