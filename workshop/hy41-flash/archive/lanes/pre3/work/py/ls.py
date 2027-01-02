import sys; sys.path.insert(0,'/srv/dev/projects/hy41-flash/pre3/work/py'); import hyg
for c in ('en','de','code','tool','long'):
    m,r=hyg.index(f'/srv/dev-bulk/builds/hy41/ref/golden/exact/{c}.hyg'); print(c,len(r),sorted({k[2] for k in r}))
    if c=='en':
        for n in sorted({k[0] for k in r}):
            ks=[k for k in r if k[0]==n]; print(' ',n,r[ks[0]][2],r[ks[0]][1],len({k[1] for k in ks}))
