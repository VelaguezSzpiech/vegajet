"""early_sim.py: waits for RAM experts with the early fetch as BUILT (clrace3): router of the next layer on the expert input of this one (norm weights of the layer before), choices
interleaved over the rows, behind the real misses, at most six in flight, wrong ones not yet begun are cancelled when the real router speaks (their evicted entry stays lost).
Data and record format: clprose/work/coldmem/earlynorm.py (12 held-out texts of routes recorded earlier; nothing is tuned on them here). SIMULATED.
Two pools as in ram_cache.hpp: 36 ordinary slots, the only targets of guesses, and 200 rolling ones (free context memory at the start of a conversation); demand takes the older of both.
216 fetch ticks (72 per card) of protection as built."""
import sys,collections; P='/srv/dev/projects/ds41-iq1m/clprose/work/coldmem/'
src=open(P+'earlynorm.py').read(); i=src.index('hit=lambda'); exec(src[:i])
def sim(rows,m,attn,ffn,T,delay,cap=6,ordin=36,roll=200,keepn=72):
    wait=need=good=waste=drop=steps=none=0
    for t in range(len(seg)):
        c=[collections.OrderedDict(),collections.OrderedDict()]; size=[ordin,roll]; tick=0; idx=np.where(txt==t)[0]; now=0.; q0=0.; prev=0.
        def has(k): return k in c[0] or k in c[1]
        def touch(k):
            nonlocal tick
            p=0 if k in c[0] else 1; tick+=1; c[p][k]=tick; c[p].move_to_end(k)
        def put(k,guess):
            nonlocal tick
            tick+=1
            room=[len(c[p])<size[p] for p in (0,1)]
            if guess:
                if not room[0]:
                    a=next(iter(c[0].values()))
                    if a+keepn>tick: tick-=1; return False
                    c[0].popitem(False)
                c[0][k]=tick; return True
            if room[0]: p=0
            elif room[1]: p=1
            else: p=0 if not roll or next(iter(c[0].values()))<=next(iter(c[1].values())) else 1; c[p].popitem(False)
            c[p][k]=tick; return True
        for q in range(0,len(idx)-rows+1,rows):
            on=q>=16; steps+=on
            for L in range(40):
                want=list(dict.fromkeys(e for r in range(rows) for e in real[idx[q+r]][L] if not hot[L,e])); router=now+attn; arr={}
                if m and L:
                    first=list(dict.fromkeys(e for z in range(m) for r in range(rows) for e in G['BN',1,L][idx[q+r]][z:z+1].tolist() if not hot[L,e])); b=max(q0,prev+delay)
                    for e in [e for e in first if not has((L,e))][:cap]:
                        if not put((L,e),True): none+=on; continue
                        if b>=router and e not in want: drop+=on; del c[0][L,e]; continue
                        b+=T; arr[e]=b; good+=on*(e in want); waste+=on*(e not in want)
                    q0=b
                end=router
                for e in want:                                   # hits are pinned first, then the misses are fetched
                    if has((L,e)):
                        if e in arr: end=max(end,arr[e]); need+=on
                        touch((L,e))
                for e in want:
                    if not has((L,e)): q0=max(q0,router)+T; end=max(end,q0); need+=on; put((L,e),False)
                wait+=on*(end-router); prev=router; now=end+ffn
    return wait/steps,need/steps,good/steps,waste/steps,drop/steps,none/steps
print('protection of the last n fetches per card, full context (36 slots) and short context (236)',flush=True)
for slots in (36,236):
  for rows,attn,ffn in ((1,120,160),(2,190,290)):
    z=sim(rows,0,attn,ffn,218.,0.,ordin=slots,roll=0)
    for k in (0,12):
        v=sim(rows,6,attn,ffn,218.,80.,ordin=slots,roll=0,keepn=k)
        print(f'keep {k} slots {slots} rows {rows} first 6: waits {z[0]:.0f} -> {v[0]:.0f} us; fetched {z[1]:.2f} per step before, early right {v[2]:.2f}, wrong {v[3]:.2f}, refused {v[5]:.2f}',flush=True)
