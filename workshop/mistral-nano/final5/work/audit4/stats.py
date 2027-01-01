import numpy as np,itertools,math
rng=np.random.default_rng(413)
names='notes learn code doc long'.split()
ds=[np.load(f+'.npy') for f in names]
for k in (4,5):
 ms=np.array([d.mean() for d in ds[:k]])
 for w in [np.ones(k),np.array([len(d) for d in ds[:k]])]:
  val=ms*w
  print(k,'docs',w,'mean',val.sum()/w.sum(),'2s p signflip',np.mean([abs(v@val)>=abs(val.sum())-1e-10 for v in np.array(list(itertools.product([-1,1],repeat=k)))]))
 print('mean +- t',ms.mean(),ms.std(ddof=1)/np.sqrt(k)*[3.182,2.776][k-4]);
for m in [1,16,32,64,128,256]:
 print('block len',m); a=[]
 for name,d in zip(names,ds):
  n=len(d); j=n//m;r=n%m;s=np.r_[0,np.cumsum(np.r_[d,d[:m]])];
  if m==1:continue
  # circular moving blocks
  v=np.zeros(50000)
  for b in range(0,len(v),1000):
   i=rng.integers(n,size=(1000,j));h=rng.integers(n,size=1000);v[b:b+1000]=(s[i+m]-s[i]).sum(1)+s[h+r]-s[h]
  a.append(v)
 x=ds+[np.hstack(ds[:4]),np.hstack(ds)];
 for i,(name,d) in enumerate(zip(names+['short','all'],x)):
  if m>1: vv=(a[i] if i<5 else np.sum(a[:i-1],axis=0))/len(d);se=vv.std();lo,hi=np.quantile(vv,[.025,.975]);p=np.mean(abs(vv-d.mean())>=abs(d.mean()))
  else:se=d.std(ddof=1)/len(d)**.5;lo,hi=d.mean()+np.array([-1,1])*1.96*se;p=math.erfc(abs(d.mean())/se/2**.5)
  print('%-6s % .7f  se %.7f  ci % .7f % .7f  centered p %.4f'%(name,d.mean(),se,lo,hi,p))
