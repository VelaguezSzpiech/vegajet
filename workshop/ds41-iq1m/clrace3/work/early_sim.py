"""early_sim.py: waits for RAM experts with the early fetch as BUILT (clrace3): router of the next layer on the expert input of this one (norm weights of the layer before), choices
interleaved over the rows, behind the real misses, at most six in flight, wrong ones not yet begun are cancelled when the real router speaks (their evicted entry stays lost).
Data and record format: clprose/work/coldmem/earlynorm.py (12 held-out texts of routes recorded earlier; nothing is tuned on them here). SIMULATED."""
import sys,collections; P='/srv/dev/projects/ds41-iq1m/clprose/work/coldmem/'
src=open(P+'earlynorm.py').read(); i=src.index('hit=lambda'); exec(src[:i])
def sim(rows,m,attn,ffn,T,delay,cap=6,slots=236):
    wait=need=good=waste=drop=steps=late=0
    for t in range(len(seg)):
        c=collections.OrderedDict(); idx=np.where(txt==t)[0]; now=0.; q0=0.; prev=0.
        for q in range(0,len(idx)-rows+1,rows):
            on=q>=16; steps+=on; prev=now
            for L in range(40):
                want=list(dict.fromkeys(e for r in range(rows) for e in real[idx[q+r]][L] if not hot[L,e])); router=now+attn; fl=[]; arr={}
                if m and L:
                    first=list(dict.fromkeys(e for z in range(m) for r in range(rows) for e in G['BN',1,L][idx[q+r]][z:z+1].tolist() if not hot[L,e])); t0=prev+delay; b=max(q0,t0)
                    for e in [e for e in first if (L,e) not in c][:cap]:
                        if b>=router and e not in want: drop+=on; c.popitem(False) if len(c)>=slots else 0; continue  # cancelled, evicted entry lost
                        b+=T; arr[e]=b; c[L,e]=1; good+=on*(e in want); waste+=on*(e not in want)
                    q0=b
                end=router
                for e in want:
                    if e in arr: end=max(end,arr[e]); need+=on
                    elif (L,e) not in c: q0=max(q0,router)+T; end=max(end,q0); need+=on
                    c[L,e]=1; c.move_to_end((L,e))
                while len(c)>slots: c.popitem(False)
                wait+=on*(end-router); prev=router; now=end+ffn
    return wait/steps,need/steps,good/steps,waste/steps,drop/steps
for rows,attn,ffn in ((1,120,160),(2,190,290),(3,220,330),(6,330,480)):
    z=sim(rows,0,attn,ffn,218.,0.)
    for m in (3,4,6):
        for d in (30.,80.):
            v=sim(rows,m,attn,ffn,218.,d); print(f'{rows} rows first {m} start {d:.0f} us late: waits {z[0]:.0f} -> {v[0]:.0f} us saved {z[0]-v[0]:.0f}; fetched {z[1]:.2f} per step, early right {v[2]:.2f}, wrong {v[3]:.2f}, cancelled {v[4]:.2f}',flush=True)
