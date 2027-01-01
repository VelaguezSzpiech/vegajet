# xfit.py   experts at 64 rows, layer 30, card 0 (v7-64-c0): card time per task against tokens per task; task = one expert's weights read once. DERIVED from MEASURED launches
import numpy as np
T=np.array([8,4,2,1.]); n=np.array([69,100,76,99.])
for w,us,weights in (('gate+up',[346.8,253.1,175.0,201.6],2*512*1536),('down',[146.9,131.2,87.0,103.9],512*1536)):
    us=np.array(us); A=np.c_[n,n*T]; W=1/us; c=np.linalg.lstsq(A*W[:,None],us*W,rcond=None)[0]; mem=weights*136/256/842e9*1e6; mac=weights/(60*64*1.725e9)*1e6
    print(f'{w}: us a task {np.round(us/n,2)} at {T.astype(int)} tokens; fit {c[0]:.2f} a task + {c[1]:.3f} a token; sum {us.sum():.0f}: per task {c[0]*n.sum():.0f}, per token slot {c[1]*(n*T).sum():.0f} | floors: read {mem:.2f} a task = {mem*n.sum():.0f}, arithmetic {mac:.3f} a token = {mac*1024:.0f} for 1024 pairs ({(n*T).sum():.0f} slots)')
