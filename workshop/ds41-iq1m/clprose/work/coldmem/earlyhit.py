"""earlyhit.py: routers fed before the attention, all 40 layers, twelve held-out texts (coldmem/early.bin of run early1). Real choice = the recorded routes.
Only experts that must come from RAM count for the gain: recall = fetched experts named early, waste = experts fetched early for nothing, per step.
Guesses: 'none' attention output left out; 'last token' = attention output of the token before in the same layer."""
import sys,collections; sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/clprose/work'); sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/clprose/work/coldmem')
import numpy as np
from exact import mat
C='/srv/dev/projects/ds41-iq1m/clprose/work/coldmem/'; REC=np.dtype([('L','u4'),('pos','u4'),('g','f4'),('x','f4',5120),('d','f4',5120)]); D=np.memmap(C+'early.bin',REC,'r')
R=collections.defaultdict(dict)
for l in open(C+'cap/all.trace'): a=list(map(int,l.split())); R[a[0]][a[1]]=a[2:]
seg=[(a[0][5:],int(a[1]),int(a[2])) for a in (l.split() for l in open(C+'cap/segments'))]; n=sum(s[2] for s in seg); print('texts',len(seg),'tokens',n,'records',len(D),'expected',40*n)
D=D[len(D)-40*n:]; hot=np.zeros((40,384),bool)
for l in open('/srv/dev/projects/ds41-iq1m/dsdense/work/qual6/place/S315_draft240GiB.place'): a,b,_,h=l.split(); hot[int(a),int(b)]=h=='1'
rows=[(t,s+p) for t,(name,s,k) in enumerate(seg) for p in range(k)]; txt=np.array([r[0] for r in rows]); real=np.array([[R[s][l] for l in range(40)] for _,s in rows])
top={}
for L in range(40):
    d=D[L::40]; assert (d['L']==L).all(); x,a,g=d['x'].astype(np.float32),d['d'].astype(np.float32),d['g'][:,None]
    G=mat(f'blk.{L}.ffn_gate_inp.weight').astype(np.float32); w=mat(f'blk.{L}.ffn_norm.weight').astype(np.float32); b=mat(f'blk.{L}.exp_probs_b.bias').astype(np.float32).ravel(); last=np.vstack([a[:1]*0,a[:-1]]); last[np.r_[True,txt[1:]!=txt[:-1]]]=0
    for n_,y in (('control',x+g*a),('none',x),('last token',x+g*last)):
        y=y/np.sqrt((y*y).mean(1,keepdims=True)+1e-20)*w; k=np.sqrt(np.logaddexp(0,y@G.T))+b; o=np.argsort(-k,1)[:,:12]; top.setdefault(n_,[]).append((o,np.take_along_axis(k,o,1)))
def per(f): return ' '.join('%.2f'%f(slice(a,a+8)) for a in range(0,40,8))
for n_,v in top.items():
    o=np.stack([x[0] for x in v],1); k=np.stack([x[1] for x in v],1)
    hit=lambda m:(real[...,None]==o[:,:,None,:m]).any(-1)
    print(f'{n_:10s} all experts found in first 6: {hit(6).mean():.3f}, by layers 0-7,8-15..: {per(lambda s:hit(6)[:,s].mean())}')
    # fetches with a cache of 236 slots per text, one-row steps; early fetch also fills the cache
    for m in (4,6,8,10):
        from collections import OrderedDict
        need=good=waste=0
        for t in range(len(seg)):
            c=OrderedDict(); idx=np.where(txt==t)[0]
            for q,i in enumerate(idx):
                for L in range(40):
                    want=[e for e in real[i,L] if not hot[L,e]]; early=[e for e in o[i,L,:m] if not hot[L,e] and (L,e) not in c]
                    miss=[e for e in want if (L,e) not in c]; good+=len(set(miss)&set(early))*(q>=16); need+=len(miss)*(q>=16); waste+=len(set(early)-set(miss))*(q>=16)
                    for e in list(early)+want:
                        c[L,e]=1; c.move_to_end((L,e))
                        if len(c)>236: c.popitem(False)
        s=sum(max(0,(txt==t).sum()-16) for t in range(len(seg))); print(f'   first {m}: fetches per step {need/s:.2f}, of them started early {good/max(need,1):.2f}, started for nothing per step {waste/s:.2f}')
