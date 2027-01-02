"""forecast.py: what every kept change should bring TOGETHER per draft step and on the same text, same steps in both arms. Nothing twice: the kernels were measured at equal slots, the slots with equal (new) kernels, and 36 -> 64
and 64 -> 188 slots are separate stretches. Slots away from 1M: today's 36 are not all it has there, the engine lends the unused K/V memory to experts (about 200 slots at 12K, 150 at 256K). SIMULATED with the real Cache class on the
routes of this text (lent_sim.cpp = clrace3's split_sim.cpp with a free number of slots in the base), lent slots taken as full ones in both arms."""
import re, subprocess
P='/srv/dev/projects/ds41-iq1m/'; SIM='/srv/dev-bulk/builds/ds41-iq1m-clprefill/draft8/lent_sim'; IN='/srv/dev-bulk/builds/ds41-iq1m-clrace3/split/in.txt'
def base(log,place): # MEASURED: mean whole step of today's arm, its RAM experts and wait
    w=[];r=[];q=[]
    for a,x,y,z in re.findall(rf'^SPEC STEP (\S+) \S+@{place} .*? wall=([\d.]+)ms .*? ram=(\d+) ram_wait=(\d+)us',open(P+log,errors='replace').read(),re.M):
        if a=='dspark-lazy-prune': w.append(float(x)); r.append(int(y)); q.append(int(z)/1e3)
    n=len(w); return sum(w)/n,sum(r)/n,sum(q)/n
def sim(full,lent_base): # RAM experts and MB per step: base -> new
    o=subprocess.run([SIM,IN,str(full),'2498560','124',str(lent_base)],capture_output=True,text=True).stdout
    v=[list(map(float,x.split())) for x in re.findall(r'^ONE p12k/\d (.*)$',o,re.M)]; return [sum(x[i] for x in v)/len(v) for i in range(4)]
for k,log,pl,kern,lent in(('12k','clprefill/work/cards/draft256b.log',12672,1.947,200),('256k','clprefill/work/cards/draft256b.log',262336,2.684,150),('1m','clprefill/work/cards/draft1m.log',1047744,1.898,0)):
    s,ram,wait=base(log,pl); a,am,b,bm=sim(64+lent,36+lent)
    if lent: sl=max(0.,wait*min(1-b/a,1-bm/am)); how=f'SIMULATED RAM experts {a:.1f} -> {b:.1f}, MB {am:.1f} -> {bm:.1f}, smaller share of the {wait:.2f} ms wait MEASURED'
    else: sl=2.220+2.330; how=f'MEASURED 2,220 (36 to 64, slots1mb) + 2,330 us (64 to 188, slotstwo1); SIMULATED RAM experts {a:.1f} -> {b:.1f}'
    print(f'{k}: today {s:.2f} ms per step (MEASURED, {ram:.1f} RAM experts); kernels {kern*1e3:.0f} us (MEASURED); slots {sl*1e3:.0f} us ({how}); together {(kern+sl)*1e3:.0f} us, {s:.2f} -> {s-kern-sl:.2f} ms, {100*(s/(s-kern-sl)-1):+.1f} % on the same text with the same steps')
