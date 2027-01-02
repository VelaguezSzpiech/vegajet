# diff.py LOG POS: layers whose experts differ, with the weights of the swapped ones, and growth of the router deviation
import re,sys,collections
P=int(sys.argv[2]); FL={}; ML=[]; cur=None; lastp=None
for x in open(sys.argv[1],errors='replace'):
    a=re.match(r'WIN1 (\d+) p(\d+) ',x)
    if a: lastp=int(a[2]); continue
    a=re.match(r'FLOWL (\d+) r(\d+) n(\d+) p(\d+) (.*)',x)
    if a and int(a[4])==P: FL[int(a[3]),int(a[2]),int(a[1])]=a[5]; continue
    a=re.match(r'M1L (\d+) (.*)',x)
    if a:
        if a[1]=='0': cur={'p':lastp}; ML.append(cur)
        cur[int(a[1])]=a[2]
D=lambda s:{int(i.split(':')[0]):float(i.split(':')[1]) for i in s.split() if ':' in i}
for n,r in sorted({k[:2] for k in FL}):
    refs=[d for d in ML if d['p']==P+r]
    if not refs: continue
    best=max(refs,key=lambda d:sum(set(D(FL[n,r,l]))==set(D(d[l])) for l in range(40)))
    dev=[];sw=[]
    for l in range(40):
        a,b=D(FL[n,r,l]),D(best[l]); c=set(a)&set(b); dev.append(max(abs(a[i]-b[i])/abs(b[i]) for i in c) if c else 9)
        if set(a)!=set(b):
            sw.append(f'L{l}: ours {[(i,round(a[i],5)) for i in set(a)-set(b)]} ref {[(i,round(b[i],5)) for i in set(b)-set(a)]} smallest kept {min(a[i] for i in c):.5f}')
    print(f'n={n} r={r} refs={len(refs)} dev by layer:',' '.join('%.0e'%d for d in dev[::3]))
    for s in sw: print('    ',s)
