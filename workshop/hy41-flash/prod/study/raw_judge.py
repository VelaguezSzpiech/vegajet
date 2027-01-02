import numpy as np
O='/srv/dev-bulk/builds/hy41/prod/'; D=np.dtype([('v','<f4'),('id','<u4')]); t=np.fromfile('/srv/dev/projects/hy41-flash/ref/work/golden/long.i32','<i4')
def best(n,k): q=np.fromfile(O+'tf/'+n,D).reshape(-1,3)[:k]; i=q['v'].argmax(1); return q['id'][np.arange(len(q)),i]
near=best('raw-q5/gr-956.best',2044); W={'5 bits':best('raw-q5/gr-516.best',2484),'8 bits':best('raw-q8/gr-516.best',2484)}; x=best('raw-q8/tf-2048.best',436)
for lo,hi in ((1400,1980),(1980,2564),(2564,2780),(2780,2999)):
    T=t[lo+1:hi+1]; n=near[lo-956:hi-956]; print(f'words {lo}..{hi} (at {lo-516}.. in the long text): right next word: short text {100*np.mean(n==T):.1f} %', *(f'| {k} {100*np.mean(w[lo-516:hi-516]==T):.1f} %, as short text {100*np.mean(w[lo-516:hi-516]==n):.1f} %' for k,w in W.items()), f'| fast reader then 8 bits {100*np.mean(x[lo-516-2048:hi-516-2048]==T):.1f} %' if lo>=2564 else '')
print('5 and 8 bits the same beyond 2048: %.1f %%'%(100*np.mean(W['5 bits'][2048:]==W['8 bits'][2048:])))
