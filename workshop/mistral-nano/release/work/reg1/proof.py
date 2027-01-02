import numpy as np,glob,struct
for fn in glob.glob('../wavesplit/group_*x3072.bin'):
 f=open(fn,'rb')
 def read(n):return struct.unpack('I'*n,f.read(4*n))
 m,rg,s,_,_=read(5)
 for j in range(s):
  n,k,flag,split,stride,q=read(6)
  assert n%8==0 and k==3072 and flag in (0,3) and stride>=n and (not flag or q>=n and n%32==0)
  x=np.fromfile(f,'i1',m*k if split else m*(k+k//8)).reshape(m,-1)
  d=(np.fromfile(f,'f',m*k//32).reshape(m,-1) if split else x[:,k:].view('f'))
  w=np.fromfile(f,'i1',k*n).reshape(n,k)
  wd=np.fromfile(f,'e',k*n//32).reshape(n,-1)
  for r in (0,n-1):
   a=(x[:,:k].astype('i')*w[r]).reshape(m,192,16).sum(2).astype('f')*(d*wd[r]).repeat(2,axis=1)
   def tree(a):
    z=a.reshape(-1,3,64).sum(1)
    while z.shape[1]>1:z=z[:,0::2]+z[:,1::2]
    return z
   for width in (8,10,16,20,30):
    assert np.array_equal(tree(a[:width]),np.concatenate([tree(t) for t in np.array_split(a[:width],range(8,width,8))]))
    assert len({(i,l) for i in range(8) for l in range(i,width,8)})==width
 print(fn,'CPU address and reduction PASS')
