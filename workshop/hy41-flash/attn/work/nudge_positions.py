import sys; sys.argv=['x','.','.']; 
src=open('nudge_ratio.py').read().split("b,n=")[0]; exec(src)
D='/srv/dev-bulk/builds/hy41/attn/lin/dumps/bundle1'
for c in ('zero','tool','de'):
    x,_=read(f'{D}/e0/{c}.hyg'); y,_=read(f'{D}/e0/n{c}.hyg'); z,_=read(f'{D}/e2/{c}.hyg')
    print(c,'pos: nudge-base new-base new-nudge')
    for p in sorted(x):
        a,u,v=(t[p].astype(float) for t in (x,y,z)); s=np.linalg.norm(a); print(f'  {p} {np.linalg.norm(u-a)/s:.2e} {np.linalg.norm(v-a)/s:.2e} {np.linalg.norm(v-u)/s:.2e}')
