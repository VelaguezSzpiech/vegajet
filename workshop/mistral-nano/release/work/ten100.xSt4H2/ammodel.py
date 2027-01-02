from routes import *
import math
for M in [20,30]:
 G=[]
 for m,data,lg,z,zs in parse("route.bin"):
  if m!=M: continue
  ids=data[10]
  # preserve anchors, weight conditional levels by natural commit rates measured in a 10-lane forced-K2 run
  p=1/(1+np.exp(-np.take_along_axis(lg,ids,axis=1).astype(float)))
  p/=p.sum(1,keepdims=True)
  prior=np.array([1.,.770,.590][:M//10])
  weights=p*np.tile(prior,10)[:,None]
  u=np.bincount(ids.ravel(),weights.ravel(),minlength=512)
  A=np.unique(ids[::M//10])
  full=(u>0).sum()
  mask=np.zeros(512,dtype=bool);mask[A]=1
  u[mask]=0
  if u.sum():
   v=u[u>0]/sum(u);k=math.ceil(math.exp(-sum(v*np.log(v)))-1e-8)
   mask[(-u).argsort()[:k]]=True
  else:k=0
  def groups(arr):return ((np.bincount(arr.ravel())+7)//8).sum()
  before=groups(ids);after=groups(ids[mask[ids]])
  G.append((len(A),full,len(A)+k,before,after,1-after/before,1-mask[ids].sum()/ids.size,weights[~mask[ids]].sum()/weights.sum()))
 print(M,len(G),'A U S groupsA groupsB savings drops lost_weight',np.mean(G,axis=0).round(4))
j=[(6144*32+768*28+2176*8+512*8+87392)*3072,3072*(512*32+1536*8),3072*((1376+1632)*28+2*4096*4)]
d=sum(j)*34/32
print('Q8',d,'bytes. W4 with 2byte scale/32 delta',d*16/34/2**20,'MiB floor delta',d*16/34/637e6,'ms')
