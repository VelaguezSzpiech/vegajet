import re,collections,sys
def rd(f):
    d=collections.defaultdict(list)
    for l in open(f):
        m=re.match(r'MEASURED T1 phase=(\S+) pos=(\d+) forward_us=([\d.]+).*greedy=(\d+).*bytes=(\d+) wait_ns=(\d+)',l)
        if m: d[m[1]].append((float(m[3])/1e3,int(m[5])/1e6,int(m[6])/1e6,int(m[4])))
    return d
a,b=map(rd,sys.argv[1:3])
for k in b:
    n=len(b[k]); q=min(n,len(a[k])); av=lambda v,i:sum(x[i] for x in v[:q])/q
    print('%-10s %d: %.1f -> %.1f ms (%.1f tok/s) copied %.0f MB wait %.1f ms same top-1 %d/%d'%(k,n,av(a[k],0),av(b[k],0),1e3/av(b[k],0),av(b[k],1),av(b[k],2),sum(x[3]==y[3] for x,y in zip(a[k],b[k])),q))
