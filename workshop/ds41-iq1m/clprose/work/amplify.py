"""amplify.py: does the MODEL enlarge the small input difference? Both inputs (step, older path) through the same double-precision layer."""
import sys; import exact as X, numpy as np
from exact import *
R=saved('survey/s6.inner.code1.40'); v=lambda n:np.frombuffer(R[n],np.float32); D=M(np.float64); cl=[10.]; pos=40
for who,L in [(w,l) for l in (38,39) for w in ('fast','base','six')]:
    kv={L:rows(np.frombuffer(R[f'ring before {L}'],np.uint8),np.frombuffer(R[f'{who} stored row {L}'],np.uint8),np.frombuffer(R[who+' compressed rows of 20'],np.uint8),pos)}
    if True:
        o={}
        for part in ('step','reference'):
            g=lambda s,l=L:v(f'{who} {part} {l} {s}'); fp=g(1,L-1); hc=post(D,g(6,L-1),g(4,L-1).reshape(4,H),fp[28:32],fp[32:48]); _,p,c=site(D,hc,L,'attn'); x=norm(D,D.c(fp[24:28])@hc,W(f'blk.{L}.attn_norm.weight')); A=post(D,attention(D,x,L,pos,kv[L]),hc,p,c)
            o[part]=(hc,x,A,g(5).astype(float),experts(D,g(5),L,np.frombuffer(R[f'{who} {part} experts {L}'],np.uint32),X.mat(f'blk.{L}.ffn_gate_inp.weight')@g(5).astype(float),10.,10.))
        d=[rel(a,b) for a,b in zip(o['step'],o['reference'])]; print(f'{who} layer {L} in double, step against older path: streams in {d[0]:.2e}, attention input {d[1]:.2e} -> streams after attention {d[2]:.2e} | expert input {d[3]:.2e} -> expert output {d[4]:.2e} | saved fp32 values: {rel(v(f"{who} step {L} 4"),v(f"{who} reference {L} 4")):.2e}, {rel(v(f"{who} step {L} 6"),v(f"{who} reference {L} 6")):.2e}',flush=True)
