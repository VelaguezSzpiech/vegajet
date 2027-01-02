"""prose.py : what the recorded prose run (prose_p12k, arm dspark-lazy-prune) and the mix of long3_m12k would reach with other pass times. Extra of real text over the replay passes (RAM experts, Engram) = measured minus trace, kept. DERIVED."""
import re,collections
L=open('/srv/dev/projects/ds41-iq1m/clrace3/work/cards/prose_p12k.log',errors='replace').read()
S=[(int(r),int(k),float(w),float(t),int(d)) for r,k,w,t,d in re.findall(r'SPEC STEP dspark-lazy-prune p12k_on@12480 s=\d+ rows=(\d) keep=(\d) wall=([\d.]+)ms target=([\d.]+)ms .*?drafted=(\d+)',L)]
n=collections.Counter(r for r,*_ in S); tok=sum(k for _,k,*_ in S); wall=sum(w for *_,w,t,d in S); print('steps by rows',dict(sorted(n.items())),'tokens',tok,'wall ms',round(wall),'tok/s',round(tok/wall*1e3,1),'drafted',sum(1 for x in S if x[4]))
tgt={m:sum(x[3] for x in S if x[0]==m)/n[m] for m in n}; rest=sum(w-t for *_,w,t,d in S)/len(S); print('target ms by rows',{m:round(v,2) for m,v in sorted(tgt.items())},'everything else per step',round(rest,2),'(draft 2.39)')
def T(c,name):
    out={}
    for f,ms in((f'm1/one_{c}.log',[1]),(f'm1/draft_{c}.log',[2,3,4,5,6])):
        v=[float(x) for x in re.search(r'^\s+([\d. ]+)\|\s*[\d.]+\s+'+name,open(f).read(),re.M)[1].split()]; out.update(zip(ms,v[:len(ms)]))
    return out
ctx=1200; meas=T(ctx,'measured'); fix={1:0,2:.92-.31,3:1.03-.53,4:1.18-.89,5:2.25-1.16,6:0}; extra={m:tgt[m]-meas[m]-fix[m] for m in n}  # the prose run had m25_fast on and csarows off, the trace the reverse (hill2 and held20, MEASURED)
ram={1:.78,2:1.51,3:2.09,4:2.55,5:5.29,6:4.55}; print('real text over the trace, ms',{m:round(v,2) for m,v in sorted(extra.items())})
mix2={1:40,2:9,3:20,4:12,5:8,6:4}
print(f"check with today's passes: {tok/sum(n[m]*(tgt[m]+rest) for m in n)*1e3:.1f} tok/s")
for name in('next','FLOOR 1','FLOOR 2','FLOOR 3'):
    p=T(ctx,name); a=lambda ex,dr:tok/sum(n[m]*(p[m]+ex(m)+dr) for m in n)*1e3
    print(f"{name:8s} rows 1/2/3/4 {p[1]:.1f} / {p[2]:.1f} / {p[3]:.1f} / {p[4]:.1f} ms | rest as recorded {a(lambda m:extra[m],rest):.0f} tok/s | RAM waits gone {a(lambda m:extra[m]-ram[m],rest):.0f} | nothing beside the pass but the draft {a(lambda m:0,rest):.0f} | man-page mix, only pass and draft {191/sum(mix2[m]*(p[m]+rest) for m in mix2)*1e3:.0f}")
f={1:104,2:121}; N=[6.3,8.8,11.5,23.0,20.5]; w=[9,20,12,8,4]; r=sum(a*b for a,b in zip(N,w))/53
print(f"early fetch in prose: {r:.1f} RAM experts per pass over the mix; at 121 us each (SIMULATED) minus 270 us of work {r*.121-.27:.2f} ms per pass, at 45 us (MEASURED on man pages) {r*.045-.27:.2f}; RAM wait per pass over the mix {sum(a*b for a,b in zip([1.51,2.09,2.55,5.29,4.55],w))/53:.2f} ms")
