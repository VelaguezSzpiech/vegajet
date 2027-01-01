"""tf_all.py RUN..   best words of card runs against the exact CPU reference and against the first run"""
import numpy as np, sys, os
V=120832; O='/srv/dev-bulk/builds/hy41/prod/tf/'; F=1900; t=np.fromfile('/srv/dev-bulk/builds/hy41/prod/tf2560.i32','<i4')
r=np.memmap(O+'exact/base.f32',np.float32,'r'); r=r[:len(r)//V*V].reshape(-1,V); D=np.dtype([('v','<f4'),('id','<u4')]); print('reference positions',F,'..',F+len(r))
B={}
for n in sys.argv[1:]:
    q=np.fromfile(O+n,D).reshape(-1,3)[:2560]; i=q['v'].argmax(1); a=np.arange(len(q)); B[n]=(q['id'][a,i],q['v'][a,i])
z=next(iter(B))
for n,(w,v) in B.items():
    for lo,hi in ((F,2048),(2048,2560)):
        hi=min(hi,F+len(r)); 
        if hi<=lo: continue
        x=np.asarray(r[lo-F:hi-F]).astype(np.float64); best=x.argmax(1); k=np.arange(hi-lo); ww=w[lo:hi]; lp=x-np.log(np.exp(x-x.max(1,keepdims=True)).sum(1,keepdims=True))-x.max(1,keepdims=True); m=hi-lo-(hi==2560)
        gap=lp[k,best]-lp[k,ww]
        print(f'{n:18s} {lo}..{hi}: best word as reference {100*(best==ww).mean():.1f} %, gap mean {gap.mean():.3f} median of the others {np.median(gap[best!=ww]) if (best!=ww).any() else 0:.2f}; right next word: cards {100*(ww[:m]==t[lo+1:lo+1+m]).mean():.1f} %, reference {100*(best[:m]==t[lo+1:lo+1+m]).mean():.1f} %; score rms {np.sqrt(((v[lo:hi]-x[k,ww])**2).mean()):.3f}; same as {z}: {100*(ww==B[z][0][lo:hi]).mean():.1f} %')
