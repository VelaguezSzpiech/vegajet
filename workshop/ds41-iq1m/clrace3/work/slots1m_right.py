"""slots1m_right.py: slot forecast with the long switches at 2 to 6 rows (repair 774ffb4f). SIMULATED expert counts, first checked on the real step sequence of slots1m, then scaled by that error.
A = steps of slots1m as run (mostly one row, chosen while many-row steps were too dear) = lower bound of drafted steps; B = steps of prose2 at 12,480, where the long switches do not matter = another text, not p1m.
Step time = all1b's time without RAM waits per row count (MEASURED) + draft and rest per row count (slots1m, MEASURED) + experts x 250 us (slots1m, MEASURED 248 to 262)."""
import io,contextlib,re,numpy as np,collections
with contextlib.redirect_stdout(io.StringIO()): import slots1m as S,slots1m_steps as Z
T={1:12.74,2:19.17,3:22.45,4:27.29,5:31.51,6:33.21}; SLOW={1:12.7,2:26.6,3:32.6,4:39.2,5:46.0,6:52.1}; D={1:1.38,2:2.6,3:2.9,4:2.85,5:3.3,6:3.7}
Z.seq0=list(Z.seq); passes=[];last=0
for l in open('cards/slots1m.log',errors='replace'):
    m=re.match(r'SPEC STEP dspark-lazy-prune-new-s(\d+) p1m\S* s=(\d+) rows=(\d) keep=(\d) .*?ram=(\d+)',l)
    if m:
        if int(m[2])<=last or not passes: passes.append((int(m[1]),[]))
        last=int(m[2]); passes[-1][1].append((int(m[3]),int(m[4]),int(m[5])))
v=S.T['p12k'][0]; at=S.T['p12k'][1]-192; w=v[at:at+383]; B=S.BIG; N=(36,64,100,150,236)
def sim(seq,n): Z.seq=seq; r=Z.refs(w,192,False); return Z.run(r,[(B,n)])[0]
f={36:[],64:[]}
for n,q in passes:
    s=sim(q,n); mm=np.mean([x[2] for x in q]); f[n].append(mm/s); print(f'check: pass with {n} slots, {len(q)} steps: simulated {s:.1f}, measured {mm:.1f} RAM experts per step, ratio {mm/s:.2f}')
r36,r64=np.mean(f[36]),np.mean(f[64]); print(f'ratio used: 36 slots {r36:.2f}, 64 and more {r64:.2f}')
A=passes[0][1]; P=[x for x in Z.seq0]
for name,q in(('A steps as run',A),('B steps of prose2',P)):
    c=collections.Counter(x[0] for x in q); words=np.mean([x[1] for x in q]); base=np.mean([T[x[0]]+D[x[0]] for x in q]); slow=np.mean([SLOW[x[0]]+D[x[0]] for x in q])
    e={n:sim(q,n)*(r36 if n==36 else r64) for n in N}
    print(f'{name}: {len(q)} steps, rows {dict(sorted(c.items()))}, {words:.2f} words per step, without RAM {base:.2f} ms (before the repair {slow:.2f})')
    for n in N: t=base+.25*e[n]; print(f'   {n:3d} slots: {e[n]:5.1f} RAM experts, step {t:.2f} ms, {1000*words/t:.1f} tok/s, saved against 36: {.25*(e[36]-e[n]):.2f} ms, against 64: {.25*(e[64]-e[n]):.2f} ms')
