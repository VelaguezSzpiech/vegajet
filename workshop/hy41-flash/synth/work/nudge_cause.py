"""nudge_cause.py CASE: per position the logit error of nudge and new against base, expert flips (layer, margin of the 16th against the 17th router logit) and the first big jump. Needs real26a/b dumps."""
import sys, numpy as np
from hyg_layers import recs
D='/srv/dev-bulk/builds/hy41/synth/dumps'; c=sys.argv[1]; N=('attn_norm','hc_attn_out','ffn_norm','moe_routed_in','ffn_moe_logits','ffn_moe_topk','ffn_moe_weights_scaled','l_out','logits','result_norm')
F={k:{(n,l,p):v for n,l,p,_,_,v in recs(f'{D}/{f}.hyg',lambda n,l,p:n in N)} for k,f in(('b',f'real26a/{c}'),('u',f'real26a/n{c}'),('n',f'real26b/{c}'))}
B=F['b']; P=sorted({p for n,l,p in B if n=='logits'}); rel=lambda x,y:float(np.linalg.norm(x.astype('f8')-y)/np.linalg.norm(x.astype('f8')))
def flips(X,p):
    o=[]
    for l in range(1,42):
        a,b=set(B['ffn_moe_topk',l,p]),set(X['ffn_moe_topk',l,p])
        if a!=b:
            z=np.sort(B['ffn_moe_logits',l,p])[::-1]; o.append(f'L{l}:{len(a-b)} margin {z[15]-z[16]:.1e} routerdiff {abs(B["ffn_moe_logits",l,p]-X["ffn_moe_logits",l,p]).max():.0e}')
    return o
print('pos | logits relL2 nudge new | maxdiff nudge new | flips nudge || flips new')
for p in P: print(p,'%.1e %.1e | %.4f %.4f |'%(rel(B['logits',-1,p],F['u']['logits',-1,p]),rel(B['logits',-1,p],F['n']['logits',-1,p]),abs(B['logits',-1,p]-F['u']['logits',-1,p]).max(),abs(B['logits',-1,p]-F['n']['logits',-1,p]).max()),flips(F['u'],p),'||',flips(F['n'],p))
w=max(P,key=lambda p:abs(B['logits',-1,p]-F['n']['logits',-1,p]).max()); print('worst position',w,'per layer: ffn_norm, routed_in, l_out relL2, nudge / new')
for l in range(42): print('L%02d'%l,' '.join('%s %.1e/%.1e'%(n,rel(B[n,l,w],F['u'][n,l,w]),rel(B[n,l,w],F['n'][n,l,w])) for n in('ffn_norm','moe_routed_in','l_out') if (n,l,w) in B))
np.save(f'/tmp/claude-1000/s/575465957431/scratchpad/{c}.npy',np.array([[[rel(B[n,l,p],F[k][n,l,p]) for l in range(1,42)] for n in('ffn_norm','l_out')] for k in 'un' for p in P]))
