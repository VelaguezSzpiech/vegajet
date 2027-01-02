import numpy as np,sys
r=np.fromfile(sys.argv[1],'f4'); ids=np.fromfile('/srv/dev/projects/ds41-iq1m/clctx/work/long/n20k.ids','i4'); N=20480
P=[];o=0
for l,ra in((2,2),(8,2),(14,2),(20,1)):
  for k in('key','kv'):
    n=N//ra;P.append((l,k,ra,r[o:o+n]));o+=n
assert o==len(r)
print('median relL2 per 1,024 words');
for l,k,ra,x in P:
  if l==2:continue
  print(l,k,' '.join('%.3f'%np.median(b) for b in x.reshape(20,-1)))
print('median per tile of 1280 (17920.. = last tiles)')
for l,k,ra,x in P:
  if l>2: print(l,k,' '.join('%.3f'%np.median(b) for b in x.reshape(16,-1)))
print('phase in the tile: first 2,2-8,8-32,32-128, rest; then median of 10 tenths')
T=1280
for l,k,ra,x in P:
  if l==2:continue
  y=x.reshape(16,T//ra); f=lambda a,b:np.median(y[1:,a//ra:max(b//ra,a//ra+1)])
  # noise of the median of the first 32 words: bootstrap over random phases of 32
  rnd=[np.median(y[1:,p:p+32//ra]) for p in range(0,T//ra-32//ra,32//ra)]
  print(l,k,'%.3f %.3f %.3f %.3f %.3f |'%(f(0,2),f(2,8),f(8,32),f(32,128),f(128,1280)),' '.join('%.3f'%np.median(b) for b in np.array_split(y[1:],10,axis=1)),'| 32-word phases: min %.3f max %.3f, first %.3f last %.3f'%(min(rnd),max(rnd),rnd[0],np.median(y[1:,-32//ra:])))
print('card split at 1280/3 multiples of 16/64: median of the 16 words behind/before 416,432,448,832,848,864,896')
for l,k,ra,x in P:
  if l<14:continue
  y=x.reshape(16,T//ra); print(l,k,' '.join('%d:%.3f/%.3f'%(c,np.median(y[:,(c-16)//ra:c//ra]),np.median(y[:,c//ra:(c+16)//ra])) for c in(416,432,448,832,848,864,896)))
print('phase mod 64 (reference path borders): first 4 words, rest')
for l,k,ra,x in P:
  if l<14:continue
  y=x.reshape(-1,64//ra); print(l,k,'%.3f %.3f'%(np.median(y[:,:4//ra]),np.median(y[:,4//ra:])))
x=P[7][3];kk=P[5][3]
print('distribution 20 kv: share >0.2 %.4f >0.3 %.4f >0.5 %.4f >1 %.5f ; 14 kv %.4f %.4f %.4f %.5f'%(*[(x>t).mean() for t in(.2,.3,.5,1)],*[(kk>t).mean() for t in(.2,.3,.5,1)]))
big=np.where(x>.5)[0]; print('rows of 20 kv >0.5:',len(big),'phase in tile',np.histogram(big%1280,bins=10,range=(0,1280))[0],'by 1024',np.histogram(big,bins=20,range=(0,N))[0])
print('worst',[(int(i),int(ids[i]),round(float(x[i]),2),round(float(kk[i//2]),2)) for i in np.argsort(-x)[:14]])
from collections import defaultdict
d=defaultdict(list)
for i in range(N): d[int(ids[i])].append(x[i])
top=sorted(((np.median(v),len(v),t) for t,v in d.items() if len(v)>=30),reverse=True)
print('words >=30 times, highest median',[(t,n,round(float(m),3)) for m,n,t in top[:10]],'lowest',[(t,n,round(float(m),3)) for m,n,t in top[-6:]])
print('corr 14kv with 20kv',np.corrcoef(np.repeat(kk,2),x)[0,1],' 8kv with 14kv',np.corrcoef(P[3][3],kk)[0,1])
for i in range(len(P)):
  l,k,ra,z=P[i]; big=np.where(z>.5)[0]; run=np.diff(big); print(l,k,'>0.5:',len(big),'neighbours',int((run==1).sum()))
print('layer 2 rows > 0.05: key',[(int(i)*2,round(float(P[0][3][i]),2)) for i in np.where(P[0][3]>.05)[0]][:20],'kv n',int((P[1][3]>.05).sum()))
b=np.where(P[1][3]>0.05)[0]*2;print('phase of layer 2 kv >0.05 in tile',np.histogram(b%1280,bins=10,range=(0,1280))[0],'by tile',np.histogram(b,bins=16,range=(0,N))[0])
