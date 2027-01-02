import model as m
B=862e6/1e6 # bytes per us /1e0 -> MB per 1000us
from collections import defaultdict
a=defaultdict(list)
for l in range(42):
    for k,(L,r,_) in m.layer(l,set()).items(): a[k,m.sparse(l)].append(r*0.862)
for (k,s),v in sorted(a.items(),key=str): print(k,'sparse' if s else 'window',len(v),'MB read per launch and card %.2f'%(sum(v)/len(v)))
