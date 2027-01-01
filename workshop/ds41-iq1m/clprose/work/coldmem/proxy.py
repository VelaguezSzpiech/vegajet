"""proxy.py: router of layer L fed with what cards 1 and 2 already hold when the attention starts: the attention input of L (another mix of the same streams). Layers 37-39, survey6."""
import sys; sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/clprose/work')
from exact import *
D=M(np.float64); T_={}
for pos in (13,24,40):
    R=saved(f'/srv/dev/projects/ds41-iq1m/clprose/work/survey/s6.inner.code1.{pos}'); v=lambda n:np.frombuffer(R[n],np.float32).astype(float)
    for L in (37,38,39):
        real=set(np.frombuffer(R[f'fast reference experts {L}'],np.uint32).tolist()); b=W(f'blk.{L}.exp_probs_b.bias').astype(float).ravel(); w=W(f'blk.{L}.ffn_norm.weight').astype(float); G=W(f'blk.{L}.ffn_gate_inp.weight').astype(float)
        f=v(f'fast reference {L} 1'); hc=v(f'fast reference {L} 0').reshape(4,H); y=v(f'fast reference {L} 2')/W(f'blk.{L}.attn_norm.weight').astype(float); x0=f[:4]@(f[8:24].reshape(4,4).T@hc)
        c=np.dot(y,x0)/np.linalg.norm(y)/np.linalg.norm(x0)
        for n,x in (('own mix',x0),('attention input',y)):
            t=T_.setdefault(n,[0,0,[]]); t[0]+=6; t[1]+=len(real&set(np.argsort(-(np.sqrt(np.logaddexp(0,G@norm(D,x,w)))+b))[:6].tolist())); t[2].append(round(c,3))
for n,(a,h,c) in T_.items(): print(f'{n}: {h} of {a} found in the first 6; cosine of the two mixes {c}')
