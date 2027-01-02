"""Busy and idle time per card of a tile timeline of the overlapped build: python3 joint_times.py FILE.tsv
Every microsecond of a card belongs to the kernel whose packet runs (first one if several) or to idle, split by what the OTHER cards do."""
import sys
from collections import Counter,defaultdict
from tile_times import slices,require
P=defaultdict(list); C={}; M=defaultdict(list)
for line in open(sys.argv[1]):
    tag,step,r,*a=line.split(); step,r=int(step),int(r)
    if tag=='P' and a[1]!='BARRIER': P[step,r].append((int(a[7]),int(a[8]),a[1].replace('vj_ds41_tile_','')))
    elif tag=='C': C[step,r]=tuple(map(int,a))
    elif tag=='M': M[step].append((a[0],int(a[1])))
layers=sorted(M); wall=sum((M[s][-1][1]-M[s][0][1])/1e6 for s in layers); print('layers',len(layers),'wall ms %.1f'%wall)
ph=Counter()
for s in layers:
    for (n,t),(_,u) in zip(M[s],M[s][1:]): ph[n]+=(u-t)/1e6
print('host phases ms',{k:round(v,1) for k,v in ph.items()})
def fam(n):
    for k in ('gu_q5k','dn_q5k','gu_','dn_','q5k_','q8_','bf16_','copy','reduce','score','value','gather'):
        if n.startswith(k): return {'gu_':'gate/up routed','dn_':'down routed','gu_q5k':'gate/up shared','dn_q5k':'down shared','q5k_':'attention q5k'}.get(k,k)
    return n
for r in range(3):
    c=Counter()
    for s in layers: c+=slices(P[s,r])
    busy=sum(c.values()); f=Counter()
    for k,v in c.items(): f[fam(k)]+=v
    print(f'card {r}: busy {busy:.1f} idle {wall-busy:.1f} ms |',' '.join(f'{k}={v:.1f}' for k,v in f.most_common(16)))
    print('   ',' '.join(f'{k}={v:.1f}' for k,v in c.most_common(26)))
