import torch,numpy as np
from ceil import *
R=torch.load('../../accept/work/cache/all16_recycle.pt',weights_only=False)
def tr(t): return t['ids'][t['a'][:,None]+np.arange(1,6)]
for g,G in (('prose',PROSE),('code',CODE)):
    print(g,'tokens per step at k rows drafted from a draft that is e tokens old; fresh on the same anchors')
    for e in range(5):
        cum=[]
        for n in G:
            t=T[n]; th=tr(t)
            ok=(t['lin_id'][:,:,0]==th) if e==0 else (R[n][e]['ids']==th[e:,:5-e])
            cum.append(np.cumprod(ok,1))
        c=np.concatenate(cum); print('  e',e,'P(first j right)',c.mean(0).round(3),'expected tokens',round(1+c.mean(0).sum(),2))
