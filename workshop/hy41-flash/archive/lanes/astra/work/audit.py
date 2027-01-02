"""Reconcile stamped durations per fixed rank, not sum of maxima. Run with trace log path and matching unstamped card time, us."""
import collections,re,sys
parts=collections.defaultdict(lambda:[0.]*3); counts=collections.Counter(); maxima={}
for line in open(sys.argv[1],errors='replace'):
    if not line.startswith('MRI layer='): continue
    row=dict(re.findall(r'(\w+)=(\S+)',line)); c=int(row['card']); t=float(row['us']); p=re.search('part=(.*?) card=',line)[1]; k=(p,row['layer'])
    maxima[k]=max(t,maxima.get(k,0)); parts[p][c]+=t
    if not c: counts[p]+=int(row['launches'])
tot=[sum(v[c] for v in parts.values()) for c in range(3)]; n=sum(counts.values()); cost=(sum(tot)/3-float(sys.argv[2]))/n
print('DERIVED',tot,'maxima',sum(maxima.values()),'n',n,'residual/launch',cost)
net={p:sum(v)/3-counts[p]*cost for p,v in parts.items()}
for p in sorted(net,key=net.get,reverse=True): print(p,counts[p],round(net[p],2),*[round(t,1) for t in parts[p]])
print('sum',sum(net.values()))
for rate in (862,776):
    q8=34/32/rate/1000; heads=30*22+12*11
    print('DERIVED us at',rate, {p:round(x,2) for p,x in dict(gate=heads*256*3072*q8,out=heads*256*3072*q8,values=heads*256*512*q8,first=41*((520+1024)*3072*q8+176*3072*2/rate/1000),ffn_out=41*(1536+512)*3072*q8,qa=(42*(1024+576)+12*128)*3072*q8).items()})
