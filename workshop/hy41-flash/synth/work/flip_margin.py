"""flip_margin.py CASE...: every expert flip of nudge and new against base with the REAL score sigmoid(logit)+bias: distance of the two experts that change places, and how far the scores themselves moved."""
import sys, struct, os, numpy as np
from hyg_layers import recs
G='/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf'
f=open(G,'rb'); rd=lambda s:struct.unpack('<'+s,f.read(struct.calcsize('<'+s))); st=lambda:f.read(rd('Q')[0]).decode('utf8','replace')
_,_,nt,nk=rd('4sIQQ'); Z={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}; al=32
def val(t):
    if t==8: return st()
    if t==9:
        e,n=rd('IQ')
        if e==8: [f.seek(rd('Q')[0],1) for _ in range(n)]
        else: f.seek(Z[e]*n,1)
        return None
    b=f.read(Z[t]); return int.from_bytes(b,'little')
for _ in range(nk):
    k=st(); v=val(rd('I')[0]); al=v if k=='general.alignment' else al
off={}
for _ in range(nt):
    n=st(); d=rd('I')[0]; s=rd(f'{d}Q'); t,o=rd('IQ')
    if 'exp_probs_b' in n: off[int(n.split('.')[1])]=(o,t)
base=(f.tell()+al-1)//al*al; bias={}
for l,(o,t) in off.items(): assert t==0; f.seek(base+o); bias[l]=np.frombuffer(f.read(2048),'<f4').astype('f8')
D='/srv/dev-bulk/builds/hy41/synth/dumps'
if __name__=='__main__':
  for c in sys.argv[1:]:
    F={k:{(n,l,p):v for n,l,p,_,_,v in recs(f'{D}/{x}.hyg',lambda n,l,p:n in('ffn_moe_logits','ffn_moe_topk'))} for k,x in(('b',f'real26a/{c}'),('nudge',f'real26a/n{c}'),('new',f'real26b/{c}'))}
    sc=lambda k,l,p:1/(1+np.exp(-F[k]['ffn_moe_logits',l,p].astype('f8')))+bias[l]
    ok=all(set(np.argsort(-sc('b',l,p),kind='stable')[:16])==set(F['b']['ffn_moe_topk',l,p]) for n,l,p in F['b'] if n=='ffn_moe_topk')
    al=[np.sort(sc('b',l,p))[::-1] for n,l,p in F['b'] if n=='ffn_moe_topk']; g=np.array([a[15]-a[16] for a in al])
    print(f'{c}: score formula reproduces every choice of the base: {ok}; choices {len(g)}, distance 16th to 17th: median {np.median(g):.1e}, below 1e-5: {(g<1e-5).sum()}, below 1e-4: {(g<1e-4).sum()}')
    for k in('nudge','new'):
        fl=[(p,l) for n,l,p in F['b'] if n=='ffn_moe_topk' and set(F['b'][n,l,p])!=set(F[k][n,l,p])]; print(f'  {k}: {len(fl)} flips'); 
        for p,l in sorted(fl)[:6]:
            a,b=sc('b',l,p),sc(k,l,p); q=np.sort(a)[::-1]; out,inn=set(F['b']['ffn_moe_topk',l,p])-set(F[k]['ffn_moe_topk',l,p]),set(F[k]['ffn_moe_topk',l,p])-set(F['b']['ffn_moe_topk',l,p]); o,i=[int(x) for x in out],[int(x) for x in inn]
            print(f'    pos {p} L{l}: out {o} in {i} distance in base {q[15]-q[16]:.2e}, scores moved by {abs(a-b).max():.1e} (those two: {abs(a-b)[o+i].max():.1e})')
