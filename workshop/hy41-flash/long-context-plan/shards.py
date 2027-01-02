"""Physical record placement experiment, CPU only, synthetic payloads."""
import csv,math,random
import numpy as np
from pathlib import Path
src=list(csv.DictReader(open('results/memory/screen.csv')))
def simulate(n,r,p,hot):
    # Alternating owner by page across three ranks after a replicated prefix.
    rng=np.random.default_rng(1229)
    owners=np.arange(n)//p%3
    pages=np.arange(n)//(3*p)
    offsets=pages*p+np.arange(n)%p
    count=0
    stores=[np.empty((math.ceil(n/(3*p))*p,r),dtype=np.uint8) for _ in range(3)]
    for i in range(0,n,2048):
        ix=np.arange(i,min(n,i+2048))
        data=rng.integers(0,256,(len(ix),r),dtype=np.uint8)
        for k in range(3):
            loc=owners[ix]==k
            stores[k][offsets[ix[loc]]]=data[loc]
    rng=np.random.default_rng(1229)
    for i in range(0,n,2048):
        ix=np.arange(i,min(n,i+2048))
        data=rng.integers(0,256,(len(ix),r),dtype=np.uint8)
        order=np.random.default_rng(i).permutation(len(ix))
        ids=ix[order]
        out=np.empty_like(data)
        for k in range(3):
            loc=owners[ids]==k
            out[loc]=stores[k][offsets[ids[loc]]]
        assert np.array_equal(data[order],out)
        count+=len(ids)
    print('roundtrip',n,r,p,count,count*r,flush=True)
for c,r in [(262144,2376),(524288,1608),(1048576,1608)]:
    for p in (16,32,64):
        simulate(c//4-512,r,p,0)
with open('results/shards.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['context','kv','slots','page_tokens','replicated_far_tokens','margin_MiB','striped_margin_MiB','max_remote_read_MiB_per_rank_per_row'])
    for row in src:
        if int(row['rank'])!=0:continue
        c,s=int(row['context']),int(row['slots'])
        r=2376 if row['kv']=='Q8' else 1608
        pools=c//4-512
        for p in (16,32,64):
            for hot in (0,8192,32768):
                bytes_layer=(hot+math.ceil((pools-hot)/(3*p))*p)*r
                striped=12*math.ceil(bytes_layer/256)*256
                gap=int(row['margin_B'])
                w.writerow([c,row['kv'],s,4*p,hot*4,round(gap/2**20,2),round((gap+s*(int(row['packed_B'])-striped))/2**20,2),round(12*512*r/2**20,2)])
