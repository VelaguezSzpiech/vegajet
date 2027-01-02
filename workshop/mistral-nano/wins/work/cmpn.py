import numpy as np,sys,glob,os
a,b,n=sys.argv[1],sys.argv[2],int(sys.argv[3]); r=[]
for f in sorted(glob.glob(a+'/*.npy')):
    g=b+'/'+os.path.basename(f)
    if not os.path.exists(g): continue
    x,y=np.load(f)[:n].astype(float),np.load(g)[:n].astype(float)
    x,y=x.reshape(len(x),-1),y.reshape(len(y),-1)
    if x.shape!=y.shape: print('shape',f,x.shape,y.shape); continue
    if 'ids' in f: r.append((np.mean([len(set(p)&set(q))/len(p) for p,q in zip(x,y)]),os.path.basename(f))); continue
    c=(x*y).sum(1)/np.maximum(1e-30,np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)); r.append((c.min(),os.path.basename(f)))
c=[v for v,f in r if 'ids' not in f]; i=[v for v,f in r if 'ids' in f]
print(a,'vs',b,len(c),'taps; below .998:',sum(v<.998 for v in c),'min',sorted((v,f) for v,f in r if 'ids' not in f)[:2],'pick overlap',round(float(np.mean(i)),4) if i else '')
