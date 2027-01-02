import re,sys
flow={};m1=[];cur=None
for x in open(sys.argv[1],errors='replace'):
    a=re.match(r'FLOWL (\d+) r(\d+) n(\d+) p(\d+) (.*)',x)
    if a: l,r,n,p=map(int,a.groups()[:4]); flow[(n,p,r,l)]=a.group(5); continue
    a=re.match(r'M1L (\d+) (.*)',x)
    if a:
        l=int(a.group(1))
        if l==0: cur={}; m1.append(cur)
        if cur is not None: cur[l]=a.group(2)
def P(s): return {int(i.split(':')[0]):float(i.split(':')[1]) for i in s.split() if ':' in i}
print('reference forwards',len(m1),[len(d) for d in m1])
for (n,p,r) in sorted({k[:3] for k in flow}):
    best=None
    for q,d in enumerate(m1):
        hit=0;first=None;dev=[]
        for l in range(40):
            if (n,p,r,l) not in flow or l not in d: continue
            a,b=P(flow[(n,p,r,l)]),P(d[l]); same=set(a)==set(b); hit+=same
            e=max([abs(a[i]-b[i])/max(abs(b[i]),1e-9) for i in a if i in b] or [9])
            dev.append((l,same,e))
            if first is None and (not same or e>1e-4): first=l
        if best is None or hit>best[0]: best=(hit,q,first,dev)
    h,q,f,dev=best
    print(f'n={n} p={p} row={r}: best reference {q}, same experts {h}/{len(dev)}, first >1e-4 at layer {f} |',' '.join(f"{l}:{e:.0e}{'' if s else '!'}" for l,s,e in dev[12:]))
