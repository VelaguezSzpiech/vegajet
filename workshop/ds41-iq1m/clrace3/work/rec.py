import torch,numpy as np
from ceil import *
R=torch.load('../../accept/work/cache/all16_recycle.pt',weights_only=False)
n='prose1'; r=R[n]; print(type(r), r.keys() if hasattr(r,'keys') else len(r))
for k,v in r.items(): print(k,{a:np.asarray(b).shape for a,b in v.items()} if hasattr(v,'items') else np.asarray(v).shape)
