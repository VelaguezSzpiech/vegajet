import re,glob
R={}
for f in sorted(glob.glob('*/work/cards/*.log')):
    A={}
    for l in open(f,errors='replace'):
        m=re.match(r'SPEC STEP (plain\S*) (\S+@\d+) s=(\d+) rows=1 .*?target=([\d.]+)ms.*?eng_kb=([\d.]+).*? ram=(\d+) ram_wait=(\d+)us',l)
        if m:
            k=(m[1],m[2]); A.setdefault(k,[])
            if int(m[3]) <= len(A[k]) and int(m[3])==1 and A[k]: k=(m[1]+'#2',m[2]); A.setdefault(k,[])
            A[k].append((float(m[4]),float(m[5]),int(m[6]),int(m[7])))
    for k,v in A.items():
        if len(v)>50: R.setdefault(k[1],[]).append((f.split('/')[0]+'/'+f.split('/')[-1],k[0],v))
for p,L in R.items():
    print('==',p,len(L)); ref=L[0][2]
    for f,a,v in L:
        n=min(len(v),len(ref)); e=[i+1 for i in range(n) if v[i][1]!=ref[i][1]]; r=[i+1 for i in range(n) if v[i][2]!=ref[i][2]]
        print(f'{f:32s} {a:22s} n={len(v)} ram={sum(x[2] for x in v)} wait_ms={sum(x[3] for x in v)/1e3:.1f} eng!={e[:4]}/{len(e)} ram!={r[:5]}/{len(r)}')
