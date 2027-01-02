"""early.py: the router of layer L fed before its attention has run: streams mixed as after the attention, only the attention output missing. Real values of survey6 (older path).
Factors of the attention site are computed from the streams entering L, so nothing here needs the attention. 'plus last attention output': guess it by that of the layer before."""
import sys; sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/clprose/work')
from exact import *
D=M(np.float64); T_={}
for pos in (13,24,40):
    R=saved(f'/srv/dev/projects/ds41-iq1m/clprose/work/survey/s6.inner.code1.{pos}'); v=lambda n:np.frombuffer(R[n],np.float32).astype(float)
    for L in (37,38,39):
        real=set(np.frombuffer(R[f'fast reference experts {L}'],np.uint32).tolist()); b=W(f'blk.{L}.exp_probs_b.bias').astype(float).ravel(); hc=v(f'fast reference {L} 0').reshape(4,H); f=v(f'fast reference {L} 1'); pre,post_,c=f[:4],f[4:8],f[8:24].reshape(4,4)
        w=W(f'blk.{L}.ffn_norm.weight'); G=W(f'blk.{L}.ffn_gate_inp.weight').astype(float); mixed=c.T@hc
        case={'control: with the attention output':v(f'fast reference {L} 4').reshape(4,H),'before the attention':mixed}
        if L>37: case['one layer earlier (streams entering L-1)']=c.T@v(f'fast reference {L-1} 0').reshape(4,H)
        for n,s in case.items():
            o=np.argsort(-(np.sqrt(np.logaddexp(0,G@norm(D,pre@s,w)))+b)); t=T_.setdefault(n,[0]*5); t[0]+=6
            for i,k in enumerate((3,6,8,12)): t[i+1]+=len(real&set(o[:k].tolist()))
for n,t in T_.items(): print(f'{n}: real experts {t[0]}, found in the first 3 / 6 / 8 / 12: {t[1:]}')
