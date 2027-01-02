import sys,re,glob
V=sys.argv[1]; T={}; names=[]
for f in sorted(glob.glob(f'/srv/dev-bulk/builds/m5n/wins/work/tune_{V}_*.log')):
    n=f.split('_')[-1][:-4]; names.append(n)
    for l in open(f):
        m=re.match(r'path rank 1 (\S+)/(\d+)\s+(\d+) stages\s+\S+ us\s+(\S+) us each',l)
        if m: T.setdefault((m[1],int(m[3])),{}).setdefault(n,[]).append(f'{m[4]}({m[2]})')
        m=re.match(r'path rank 1: span (\S+) us',l)
        if m: T.setdefault((' span',0),{})[n]=[m[1]]
        if 'engine:' in l and 'rank' not in l: print(n,l.strip())
print(names)
for k in sorted(T): print(k[0],k[1],' | '.join(','.join(T[k].get(n,['-'])) for n in names))
