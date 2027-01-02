"""why.py LENGTH LOG LOG : where the time on the same text went, base against new. Splits the gain into cheaper steps (today's own mix of rows, mean wall per row count of each arm) and fewer steps / other mix (drafting). Mean over the passes."""
import re,sys
sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/clprefill/work'); import combined_read as c
S={c.A:[],c.B:[]}; np=0
for f in sys.argv[2:]:
    for a,p,s,r,w,ram,wait,at,d,fo in c.STEP.findall(open(f,errors='replace').read()):
        if a in S: S[a].append((int(r),float(w),int(ram),int(wait)/1e3)); np+=int(s)==1
np/=2; words=191*np; o={}
for a,q in S.items():
    n=len(q); by={r:[x for x in q if x[0]==r] for r in range(1,7)}; o[a]=dict(n=n,T=sum(x[1] for x in q),m={r:sum(x[1] for x in v)/len(v) if v else None for r,v in by.items()},c={r:len(v) for r,v in by.items()},w=sum(x[3] for x in q)/n)
    print(f"{sys.argv[1]} {a}: {words/n:.2f} words per step, {n/np:.1f} steps per pass, mean step {o[a]['T']/n:.2f} ms, rows per step {sum(x[0] for x in q)/n:.2f}, RAM experts {sum(x[2] for x in q)/n:.1f}, wait {o[a]['w']:.2f} ms; steps by rows {[round(v/np,1) for v in o[a]['c'].values()]}; ms by rows {[round(v,2) if v else None for v in o[a]['m'].values()]}")
A,B=o[c.A],o[c.B]; mix=lambda cnt,m,z: sum(k*(m[r] if m[r] else z[r]) for r,k in cnt.items())
same=mix(A['c'],B['m'],A['m']); print(f"{sys.argv[1]}: steps of base with the times of new: {A['T']/np:.0f} -> {same/np:.0f} ms per pass = {100*(A['T']/same-1):+.1f} % (cheaper steps, {(A['T']-same)/A['n']*1e3:.0f} us per step, of it RAM wait about {(A['w']-B['w'])*1e3:.0f}); rest to {B['T']/np:.0f} ms = {100*(same/B['T']-1):+.1f} % (other drafting: more words per step); together {100*(A['T']/B['T']-1):+.1f} %")
