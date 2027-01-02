"""Engine rule (arm 19/25, V3) against my rule with fits from other texts, same costs, same texts."""
from pol import *
src=open('../../accept/work/explore_c3_mega12.py').read().split("modes = [")[0]
g={}; exec(compile(src,'x','exec'),g); sim=g['sim_prompt']; tr=g['traces']
for nm,(V,B,C) in list(CV.items()):
    for gn,G in (('PROSE',PROSE),('THINK',THINK),('CODE',CODE)):
        x=[sim(tr[n],dict(V=V,B=B,C=C,skip_eng=.25),'V3_CURR') for n in G]; a=1000*sum(q[0] for q in x)/sum(q[1] for q in x); r=run(G,V,B,C)
        print('%-28s %-5s engine rule %.1f  mine %.1f  | per text'%(nm,gn,a,r[0]),' '.join('%.0f/%.0f'%(1000*q[0]/q[1],r[3][n]) for q,n in zip(x,G)))
