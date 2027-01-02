import collections,re,sys
n=sys.argv[1]; v=[]
for l in open(n+'.log'):
    if m:=re.match(r'MEASURED T1 phase=time pos=(\d+) forward_us=([\d.]+)',l): v.append((int(m[1]),float(m[2])/1e3))
    if 'STOPPED' in l or 'FAILED' in l or 'peak memory' in l or 'evicted_ms=' in l and 'evicted_ms=0' not in l: print(l.strip()[:160])
av=lambda a,b:sum(x for p,x in v if a<=p<b)/max(1,sum(a<=p<b for p,_ in v))
print(n,'ms per token: pos 20-200 %.2f, 700-1000 %.2f (%.1f tok/s)'%(av(20,200),av(700,1000),1e3/max(1e-9,av(700,1000))))
s=collections.defaultdict(float); pos=set()
for l in open(n+'/mri.tsv').read().splitlines()[1:]:
    a=l.split(); pos.add(a[0]); s[a[3],int(a[1])]+=max(0,float(a[5])-1.8)
k=len(pos)*40
print(' '.join('%s %s'%(o,'/'.join('%.0f'%(s[o,r]/k) for r in range(3) if s[o,r])) for o in sorted({o for o,_ in s},key=lambda o:-s[o,0]) if s[o,0]/k>=1), '| sum',[round(sum(x for (o,q),x in s.items() if q==r)/k) for r in range(3)])
