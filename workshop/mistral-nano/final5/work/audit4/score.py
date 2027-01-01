import numpy as np,time
from pathlib import Path
w=Path('../../../final4/work'); W=np.memmap(w/'nll/W.f32',dtype='f',mode='r').reshape(262144,3072)
for name in ['doc','code','notes','learn','long']:
 t=time.time(); path=w/('nll2' if name=='long' else 'nll'); y=np.loadtxt(path/(name+'.ids'),dtype=int).reshape(-1)[1:]; n=len(y)
 H=np.vstack([np.fromfile(path/f'{name}_c{c}.f32',dtype='f').reshape(n+1,3072)[:-1] for c in [4,32]])
 z=np.full(2*n,-np.inf); tgt=np.zeros(2*n); Y=np.tile(y,2); mx=z.copy(); arg=np.zeros(2*n,dtype=int)
 for i in range(0,len(W),2048):
  x=H@W[i:i+2048].T; j=np.where((Y>=i)&(Y<i+2048))[0]; tgt[j]=x[j,Y[j]-i]; m=x.max(1); ok=m>mx; arg[ok]=x[ok].argmax(1)+i;mx[ok]=m[ok]; x-=m[:,None]; np.exp(x,out=x); z=np.logaddexp(z,m+np.log(x.sum(1,dtype='d')))
 a,b=(z-tgt).reshape(2,n); d=b-a;np.save(name,d);print(name,time.time()-t,a.mean(),b.mean(),d.mean(),d.std()/n**.5,abs(d).mean(),abs(d).max(),(arg[:n]!=arg[n:]).sum(),flush=True)
