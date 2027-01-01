"""nudge_ratio.py BASEDIR NEWDIR CASE...: relL2 of the logits of the new build and of the nudged base against the base, over the positions all three reached with the same tokens. Exit 1 if a case is above 3 x."""
import sys, os, struct, numpy as np
def read(path):
    L,B={}, {}
    with open(path,'rb') as f:
        assert f.read(4)==b'HYG1'
        while f.read(4)==b'REC1':
            n=f.read(struct.unpack('<I',f.read(4))[0]).decode(); _,p,k,nd=struct.unpack('<iiII',f.read(16)); c=int(np.prod(struct.unpack(f'<{nd}Q',f.read(8*nd))))
            v=np.frombuffer(f.read(4*c),'<f4' if k==0 else '<i4')
            if n=='logits': L[p]=v
            elif n=='argmax': B[p]=int(v[0])
    return L,B
b,n=sys.argv[1:3]; bad=0
for c in sys.argv[3:]:
    (x,bx),(y,by),(z,bz)=read(f'{b}/{c}.hyg'),read(f'{b}/n{c}.hyg'),read(f'{n}/{c}.hyg'); r=[]; note='all tokens equal'
    for p in sorted(x):
        a,u,v=(t[p].astype(np.float64) for t in (x,y,z)); s=np.linalg.norm(a); r.append((np.linalg.norm(u-a)/s,np.linalg.norm(v-a)/s))
        if not bx[p]==by[p]==bz[p]:
            g=np.sort(a)[-2:]; note=f'tokens part at {p}: base {bx[p]} nudge {by[p]} new {bz[p]}, base distance {g[1]-g[0]:.4f}, largest difference new {abs(v-a).max():.4f} nudge {abs(u-a).max():.4f}'; break
    r=np.array(r); m,k=np.median(r,0),np.sqrt((r**2).mean(0)); ok=m[1]<=3*m[0] and k[1]<=3*k[0]; bad|=not ok
    print(f'{c:5} {len(r):2} positions: nudge median {m[0]:.2e} rms {k[0]:.2e} | new median {m[1]:.2e} rms {k[1]:.2e} | ratio {m[1]/m[0]:.2f} / {k[1]/k[0]:.2f} {"ok" if ok else "ABOVE 3"} | {note}')
sys.exit(bad)
