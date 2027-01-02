import sys; sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/clprose/work')
from exact import *
D=M(np.float64)
for pos in (13,40):
    R=saved(f'/srv/dev/projects/ds41-iq1m/clprose/work/survey/s6.inner.code1.{pos}'); v=lambda n:np.frombuffer(R[n],np.float32)
    for L in (37,38,39):
        real=set(np.frombuffer(R[f'fast reference experts {L}'],np.uint32).tolist()); z=v(f'fast reference scores {L}').astype(float); b=W(f'blk.{L}.exp_probs_b.bias').astype(float).ravel()
        hc=v(f'fast reference {L} 4').reshape(4,H).astype(float); pre,_,_=site(D,hc,L,'ffn'); x=norm(D,pre@hc,W(f'blk.{L}.ffn_norm.weight')); f=v(f'fast reference {L} 1'); top=lambda s:len(real&set(np.argsort(-s)[:6].tolist()))
        s=np.sqrt(np.logaddexp(0,z)); print(pos,L,'pre wrong by %.1e, input wrong by %.1e'%(rel(pre,f[24:28]),rel(x,v(f'fast reference {L} 5'))),'| found of 6: sqrt softplus + b',top(s+b),'z + b',top(z+b),'softplus + b',top(np.logaddexp(0,z)+b),'z',top(z),'sigmoid + b',top(1/(1+np.exp(-z))+b),'s*b',top(s*b), 'real',sorted(real),'bias range %.2f %.2f'%(b.min(),b.max()))
