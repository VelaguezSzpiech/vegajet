"""layer_error.py: does gu64 add more error in one layer or format than the nudge? Per layer and position, only where neither arm has a flip there or earlier in the step:
growth = relL2(l_out) / relL2(ffn_norm), i.e. what the MoE half makes of its input error. Median over all six cases; a wrong block in one format would stand out."""
import numpy as np
from hyg_layers import recs
D='/srv/dev-bulk/builds/hy41/synth/dumps'; R={'u':{},'n':{}}; I={'u':{},'n':{}}
rel=lambda x,y:np.linalg.norm(x.astype('f8')-y)/np.linalg.norm(x.astype('f8'))
for c in('en','de','code','tool','zero','own'):
    F={k:{(n,l,p):v for n,l,p,_,_,v in recs(f'{D}/{f}.hyg',lambda n,l,p:n in('ffn_norm','l_out','ffn_moe_topk','moe_routed_in'))} for k,f in(('b',f'real26a/{c}'),('u',f'real26a/n{c}'),('n',f'real26b/{c}'))}
    for p in sorted({p for _,_,p in F['b']}):
        for k in 'un':
            for l in range(1,42):
                if set(F['b']['ffn_moe_topk',l,p])!=set(F[k]['ffn_moe_topk',l,p]): break
                i,o=rel(F['b']['ffn_norm',l,p],F[k]['ffn_norm',l,p]),rel(F['b']['l_out',l,p],F[k]['l_out',l,p])
                if i>0: R[k].setdefault(l,[]).append(o/i); I[k].setdefault(l,[]).append(o)
G=lambda l:'IQ2_XXS' if l<=5 else 'IQ2_S' if l<=14 else 'mixed' if l==15 else 'IQ3_XXS' if l<=18 else 'IQ3_S' if l<=29 else 'IQ4_XS'
print('layer format | samples | growth nudge / gu64 (median) | largest growth nudge / gu64 | l_out error nudge / gu64 (median)')
m=lambda f,v:f(v) if len(v) else float('nan')
for l in range(1,42):
    r,q=[X[k].get(l,[]) for X in(R,) for k in 'un'],[I[k].get(l,[]) for k in 'un']; print('L%02d %-7s %3d %3d | %.2f %.2f | %6.1f %6.1f | %.1e %.1e'%(l,G(l),len(r[0]),len(r[1]),m(np.median,r[0]),m(np.median,r[1]),m(max,r[0]),m(max,r[1]),m(np.median,q[0]),m(np.median,q[1])))
