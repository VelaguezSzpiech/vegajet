"""slots_auto.py: 64 slots against the number that really fits, with the step sequences of slots1mb (long switches at every row count). SIMULATED expert counts on the routes p12k (tail of p1m), checked on
the four measured passes and scaled by that error; RAM expert cost from the same log. The man pages have no recorded routes: there only a bound, the whole measured wait."""
import io,contextlib,re,numpy as np,collections
with contextlib.redirect_stdout(io.StringIO()): import slots1m as S,slots1m_steps as Z
LOG='cards/slots1mb.log'; passes={}; cur={}
for l in open(LOG,errors='replace'):
    m=re.match(r'SPEC STEP dspark-lazy-prune-new-s(\d+) (p1m|m1m)\S* s=(\d+) rows=(\d) keep=(\d) .*?ram=(\d+) ram_wait=(\d+)us',l)
    if m:
        t=m[2]; L=passes.setdefault(t,[])
        if int(m[3])<=cur.get(t,0) or not L: L.append((int(m[1]),[]))
        cur[t]=int(m[3]); L[-1][1].append(tuple(int(m[i]) for i in (4,5,6,7)))
mem=[int(x) for x in re.findall(r'MEASURED SPEC-MEMORY \S+ card 0: .*?beside it (\d+)',open(LOG,errors='replace').read())]+[int(x) for x in re.findall(r'MEASURED SPEC-MEMORY \S+ card [12]: .*?beside it (\d+)',open(LOG,errors='replace').read())]
SLOT=290979840//64; CAP=33822867456; ARENA=32908509184; used=max(mem)
print(f'beside the big block, all readings: {min(mem)/1e6:.1f} to {used/1e6:.1f} MB')
pick={}
for r in (0,160,192,200,256): r*=2**20; pick[r]=64+(CAP-ARENA-max(r,used))//SLOT; print(f'reserve {max(r,used)/1e6:.0f} MB in place of 900: {pick[r]} slots')
AUTO=132
v=S.T['p12k'][0]; at=S.T['p12k'][1]-192; w=v[at:at+383]; B=S.BIG
def sim(q,n): Z.seq=[x[:3] for x in q]; return Z.run(Z.refs(w,192,False),[(B,n)])[0]
f=[]
for n,q in passes['p1m']:
    s=sim(q,n); mm=np.mean([x[2] for x in q]); f.append((n,mm/s)); print(f'p1m {n} slots: {len(q)} steps, {np.mean([x[1] for x in q]):.2f} words per step, simulated {s:.1f}, measured {mm:.1f}, ratio {mm/s:.2f}, {sum(x[3] for x in q)/sum(x[2] for x in q):.0f} us per expert')
k=np.mean([r for n,r in f if n==64])
for n,q in passes['p1m']:
    c=sum(x[3] for x in q)/sum(x[2] for x in q)/1000; e={m:k*sim(q,m) for m in(64,100,150,AUTO,220,236,4000)}
    print(f'p1m, steps of the pass with {n}:',' | '.join(f'{m} slots {x:.1f} experts, saved {c*(e[64]-x):.2f} ms' for m,x in e.items()))
for n,q in passes['m1m']: print(f'm1m {n} slots: {len(q)} steps, {np.mean([x[2] for x in q]):.2f} RAM experts, WHOLE wait {np.mean([x[3] for x in q])/1000:.2f} ms per step = most that any number of slots can save')
