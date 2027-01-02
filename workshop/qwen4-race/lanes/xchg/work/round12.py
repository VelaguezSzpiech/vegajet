import numpy as np
exec(open('work/vectors.py').read().split('x.tofile')[0])
# A scale spans 8 adjacent lanes x 4 stripes separated by 512 channels.
def q8(x,group,exception):
 a=x.reshape(-1,4,512//group,group).transpose(0,2,1,3)
 top=np.abs(a).max(axis=(2,3),keepdims=True)
 if exception:
  mask=np.abs(a)==top
  second=np.where(mask,0,np.abs(a)).max(axis=(2,3),keepdims=True)
  scale=second*(np.float32(1)/126)
  out=np.where(mask,a,np.rint(a/np.where(scale==0,1,scale))*scale)
 else:
  scale=top*(np.float32(1)/127)
  out=np.rint(a/np.where(scale==0,1,scale))*scale
 return out.transpose(0,2,1,3).reshape(-1,2048)
def half(x): return x.astype('f2').astype('f4')
x=half(x); y=half((x[0]+x[1])+x[2]); rows=lambda a:np.linalg.norm(a,axis=1)
for group in [8,16]:
 for mode in [False,True]:
  mid=q8(x[1],group,mode); z=q8(half((x[0]+mid)+x[2]),group,mode)
  print('block',group*4,'exception',mode,'wire bytes',2048+2048//group+64,'L2',np.linalg.norm(z-y)/np.linalg.norm(y),'worst',max(rows(z-y)/rows(y)),'first30',np.linalg.norm((z-y)[:30])/np.linalg.norm(y[:30]))
