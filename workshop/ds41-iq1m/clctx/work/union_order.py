#!/usr/bin/env python3
"""Does the order of the six-row union (vj_ds41_iq1m_csa_m6_union) depend on which thread comes first? Same hash table on the CPU, the 3,072 inserts in
random interleavings, 512 picks per row, rows overlapping like neighbouring positions. Prints how many of 20 interleavings give another list."""
import random
def table(keys, order):
    t=[None]*4096
    for x in order:
        k,b=keys[x]; s=(k^(k>>10))&4095
        while t[s] is not None and t[s][0]!=k: s=(s+1)&4095
        t[s]=(k,(t[s][1] if t[s] else 0)|1<<b)
    return [x for x in t if x is not None]
def fixed(keys, order):
    """vj_ds41_iq1m_union_order: same table, then every pick whose row is the lowest in the mask writes its entry, picks in their own order."""
    t=[None]*4096; at={}
    for x in order:
        k,b=keys[x]; s=(k^(k>>10))&4095
        while t[s] is not None and t[s][0]!=k: s=(s+1)&4095
        t[s]=(k,(t[s][1] if t[s] else 0)|1<<b); at[x]=s
    return [t[at[x]] for x,(k,b) in enumerate(keys) if t[at[x]][1]&-t[at[x]][1]==1<<b]
random.seed(1)
for n in (600,1200,2048,4096,6000,8192,32768,131072,262144,524288,1048000):
    base=random.sample(range(n),min(n,512)); keys=[]
    for b in range(6):
        row=set(random.sample(base,min(len(base),460)))
        while len(row)<min(n,512): row.add(random.randrange(n))
        keys+=[(k,b) for k in row]
    ref=table(keys,range(len(keys))); other=0; sets=True; new=fixed(keys,range(len(keys))); moved=0; same=sorted(new)==sorted(ref); row0=[k for k,b in keys if b==0]==[k for k,m in new[:min(n,512)]]
    for _ in range(20):
        o=list(range(len(keys))); random.shuffle(o); r=table(keys,o)
        other+=r!=ref; sets&=sorted(r)==sorted(ref); moved+=fixed(keys,o)!=new
    print(f'rows in the index {n:8d}: {len(ref):5d} entries, order differs in {other:2d} of 20, same entries and masks: {sets} | fixed order differs in {moved:2d} of 20, entries and masks as the old list: {same}, row 0 in its own order: {row0}')
