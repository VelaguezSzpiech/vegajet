import sys
sys.path.insert(0,'../src/tools/q4a')
import reference as r
from gold import trace,Shards
import numpy as np
orig = r.update_index
def kv(q,state,gamma):
    k,v,x = state['kv'][-1]
    state['kv'][-1] = k.astype('e').astype('f'),v.astype('e').astype('f'),x
    return orig(q,state,gamma)
r.update_index = kv
route = r.route
routes=[]
def log(z):
    a,b=route(z)
    t=np.argsort(-z[0])[:9]
    routes.append((t.tolist(),float(z[0,t[7]]-z[0,t[8]])))
    return a,b
r.route = log
for i,rec in enumerate(trace(Shards(sys.argv[1]),[1],16)):
    np.savez(f'kv14-{i}.npz',**rec)
    print(i,sorted(enumerate(routes),key=lambda p:p[1][1])[:2],flush=True)
    routes.clear()
