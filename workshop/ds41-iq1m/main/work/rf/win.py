import re,sys,collections
F={};M=collections.defaultdict(list);R=collections.defaultdict(list);FR={}
for x in open(sys.argv[1],errors='replace'):
    a=re.match(r'WINF (\d+) r(\d+) n(\d+) p(\d+) ([0-9a-f]+)',x)
    if a: F[int(a[3]),int(a[4])+int(a[2]),int(a[1])]=bytes.fromhex(a[5]); continue
    a=re.match(r'WIN1 (\d+) p(\d+) ([0-9a-f]+)',x)
    if a: M[int(a[2]),int(a[1])].append(bytes.fromhex(a[3]))
for n in (1,2,3,4,6):
    for p in range(16,16+n):
        o=[]
        for l in range(40):
            v=F.get((n,p,l)); w=M.get((p,l))
            if v is None or not w: continue
            d=min((sum(a!=b for a,b in zip(v[:512],k[:512])),sum(a!=b for a,b in zip(v[512:],k[512:]))) for k in w)
            if d!=(0,0): o.append(f'{l}:{d[0]}/{d[1]}')
        print(f'n={n} row={p-16}: layers with differing window bytes (values/scales):',' '.join(o) or 'none')
