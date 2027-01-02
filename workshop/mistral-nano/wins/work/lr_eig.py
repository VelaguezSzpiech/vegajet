import numpy as np,scipy.linalg as L,time
t=time.time(); C=np.fromfile('lr/C.f32',np.float32).reshape(3072,3072)
w,V=L.eigh(C.astype(np.float64)); V=V[:,::-1].astype(np.float32); w=w[::-1]; V.tofile('lr/V.f32'); c=np.cumsum(w)/w.sum()
print('eig s',time.time()-t,{r:round(float(c[r-1]),3) for r in (128,256,384,512,768,1024,1536)})
