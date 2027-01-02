"""real.py: inputs of the attention core of layers 38, 39 (clprose survey6, real card values; q computed from them in double as exact.py does, stored as fp32)
-> csa/real/L.POS.WHO.bin: magic, pos, rows, q[64*512] f32, sink[64], freq[32], ring[128*528], new[528], cmp[rows*288]"""
import sys,struct,numpy as np
sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/clprose/work'); import os; os.chdir('/srv/dev/projects/ds41-iq1m/clprose/work')
from exact import *
D=M(np.float64)
for L in (38,39):
    b=f'blk.{L}.attn_'
    for pos in (40,24,13):
        R=saved(f'survey/s6.inner.code1.{pos}'); v=lambda n:np.frombuffer(R[n],np.float32)
        for who in ('fast','six'):
            g=lambda s,l=L:v(f'{who} step {l} {s}'); fp,ft=g(1,L-1),g(1)
            ref=lambda s,l:v(f'{who} reference {l} {s}')
            hc=post(D,g(6,L-1),g(4,L-1).reshape(4,H),fp[28:32],fp[32:48]); x=norm(D,fp[24:28].astype(float)@hc,W(f'blk.{L}.attn_norm.weight'))
            q=D.mul(W(b+'q_b.weight'),norm(D,D.mul(W(b+'q_a.weight'),x),W(b+'q_a_norm.weight'))).astype(np.float32)
            c=np.frombuffer(R[who+' compressed rows of 20'],np.uint8); n=min(len(c)//288,pos+1)
            open(f'/srv/dev/projects/ds41-iq1m/clattn/work/csa/real/{L}.{pos}.{who}.bin','wb').write(struct.pack('<4I',0x4c414552,pos,n,0)+q.tobytes()+np.asarray(W(b+'sinks.weight'),np.float32).tobytes()+freq().astype(np.float32).tobytes()+R[f'ring before {L}']+R[f'{who} stored row {L}']+c[:n*288].tobytes())
            print(L,pos,who,'rows',n,'q',q.shape,float(np.abs(q).max()),len(R[f'ring before {L}']),len(R[f'{who} stored row {L}']),flush=True)
