import torch,numpy as np
C='/srv/dev/projects/ds41-iq1m/accept/work/cache/'
t=torch.load(C+'all16_traces.pt',weights_only=False)
out={}
for n,v in t.items():
    for k,x in v.items(): out[n+'/'+k]=np.asarray(x)
np.savez_compressed('cache/all16.npz',**out)
print({n:len(v['a']) for n,v in t.items()})
