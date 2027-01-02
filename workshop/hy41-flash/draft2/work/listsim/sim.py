#!/usr/bin/env python3
"""sim.py   expert list, old (shared memory) and new (lane masks) built code in the simulator: every word against the rule of dr_list, k = 1..4, with illegal choices."""
import sys, struct; sys.path.insert(0,'/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
B='/srv/dev-bulk/builds/hy41/draft2/list/'; rng=np.random.default_rng(3); N='vj_hy41_rows_list'
print('simulator',open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12])
def want(ids,k):
    ok=all(len(set(r))==16 and max(r)<512 for r in ids[:k].tolist()); r=ids[:k] if ok else np.tile(np.arange(16),(k,1)); pos={}
    for j,e in enumerate(r.reshape(-1).tolist()): pos.setdefault(e,[]).append(j)
    o=sorted(pos.items(),key=lambda x:-len(x[1])); L=[sum((len(p)>=q)<<(8*(q-1)) for _,p in o) for q in (1,2,3,4)]
    w=[sum(L),k]
    for e,p in o: p=p+[p[0]]*(4-len(p)); w+=[e,p[0]|p[1]<<8|p[2]<<16|p[3]<<24]
    return np.array(w,np.uint32),ok
fail=0
for tag in ('old','new'):
    c=isa.Code(B+tag+'/'+N+'.hsaco')
    for k in (1,2,3,4):
        us=[];bad=0;T=3 if tag=='old' else 24
        for t in range(T):
            ids=np.full((4,16),0xdeadbeef,np.uint32); pool=(16,20,32,64,512)[t%5]
            for r in range(k): ids[r]=rng.permutation(pool)[:16]
            if t%6==4: ids[rng.integers(k),rng.integers(16)]=512+rng.integers(9)*0x10000000
            if t%6==5: ids[0,3]=ids[0,11]
            w,ok=want(ids,k); a=ids.reshape(-1).copy(); l=np.full(1024,0x5a5a5a5a,np.uint32); s=np.zeros(1024,np.uint32); r0=0x100000000000
            segs=[(r0,a.view(np.uint8)),(r0*2,l.view(np.uint8)),(r0*3,s.view(np.uint8))]
            r=card.launch(c,N,struct.pack('<QQQII',r0,r0*2,r0*3,k,512),(64,1,1),(64,1,1),segs,threads=1,dry=False); us.append(r['us'])
            g=np.frombuffer(segs[1][1],np.uint32); bad+=not((g[:len(w)]==w).all() and (g[len(w):]==0x5a5a5a5a).all() and s[0]==(0 if ok else 1) and not s[1:].any())
        fail+=bad; print(f'{tag} k={k}: {np.mean(us):6.2f} us simulated, {T} choices, {bad} wrong',flush=True)
print('FAIL' if fail else 'PASS')
