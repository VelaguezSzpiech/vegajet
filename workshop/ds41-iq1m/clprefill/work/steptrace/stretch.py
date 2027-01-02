"""stretch.py LOG... : slow stretches of drafted passes from the SPEC STEP lines alone. DERIVED.
Excess of a step = target time - RAM wait - quiet time of its row count (25 % quantile over all passes of the same log and text, plain included for 1 row).
Slow stretch: running median of 15 steps of the excess above 1.0 ms, at least 15 steps long. Gain = sum of the excess inside, taken off the pass time. Fixed before any log but steptrace1 was read; checked on steptrace1 (known: steps 47 to 131).
Changed once after the first reading: arms with and without '-new' have other switches and get their own quiet times (score1?_on)."""
import sys,re,collections,statistics as st
Rx=re.compile(r'SPEC STEP (\S+) (\S+) s=(\d+) rows=(\d+) keep=(\d+) wall=([\d.]+)ms target=([\d.]+)ms.*?ram_wait=(\d+)us(?:.*?run_delay=(-?\d+)us forced=(-?\d+))?')
for f in sys.argv[1:]:
    P=[];last=None
    for l in open(f,errors='replace'):
        m=Rx.match(l)
        if not m: continue
        a,t,s,r,k,w,tg,rw,rd,fo=m.groups(); s=int(s)
        if last is None or last[:2]!=(a,t) or s<=last[2]: P.append((a,t,[]))
        last=(a,t,s); P[-1][2].append((int(r),int(k),float(w),float(tg)-int(rw)/1e3,int(rd or -1),int(fo or -1)))
    q=collections.defaultdict(list)
    for a,t,S in P:
        for x in S: q[t,a.endswith('-new'),x[0]].append(x[3])
    base={k:st.quantiles(v,n=4)[0] if len(v)>3 else min(v) for k,v in q.items()}
    print('==',f.split('/')[-1])
    tot=[0,0,0]
    for a,t,S in P:
        e=[x[3]-base[t,a.endswith('-new'),x[0]] for x in S]; n=len(e); med=[st.median(e[max(0,i-7):i+8]) for i in range(n)]; on=[m>1. for m in med]; runs=[];i=0
        while i<n:
            j=i
            while j<n and on[j]==on[i]: j+=1
            if on[i] and j-i>=15: runs.append((i,j))
            i=j
        w=sum(x[2] for x in S); k=sum(x[1] for x in S); g=sum(max(0,e[i]) for u,v in runs for i in range(u,v)); tot=[tot[0]+k,tot[1]+w,tot[2]+g] if 'dspark' in a else tot; rd=sum(max(0,x[4]) for x in S)/1e3
        print(f"  {t:16s} {a:26s} steps {n:4d} {k/w*1e3:6.1f} tok/s (steps only) | slow: {' '.join(f'{u+1}-{v}' for u,v in runs) or '-':22s} excess {g:6.1f} ms -> {k/(w-g)*1e3:6.1f} tok/s | run-queue wait in all {rd:.1f} ms")
    if tot[1]: print(f'  all drafted passes together: {tot[0]/tot[1]*1e3:.1f} -> {tot[0]/(tot[1]-tot[2])*1e3:.1f} tok/s')
