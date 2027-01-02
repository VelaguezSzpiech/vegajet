# Ceiling of MTP with this draft head at MEASURED verify costs. Two idealised cases per prompt (from the fixed k=3 runs):
#  A: drafts free, perfect foresight: only drafts that turn out right are verified. Step = T(1 + accepted).
#  B: same foresight, but each draft made costs the measured 0.76 ms (accepted + 1, at most 3).
# need: how much of today's T(M) an idealised step A may cost for 2x.
import json
T={1:4.54,2:6.25,3:7.70,4:8.82}  # best measured ms per step: v30 full29.log, neonmtp tree_dev1.log
S=[[],[]]
for f in ('fresh32.log','needle.log'):
    R={}
    for l in open(f):
        if l.startswith('VJ_M5N_RESULT'):
            d=json.loads(l.split(' ',1)[1]); R[d['id']]=d
    for i,d in R.items():
        if not i.endswith('/k3'): continue
        raw=R[i[:-3]+'/raw']; r=1000*(len(raw['ids'])-1)/raw['decode_ms']
        a=[h/max(1,t) for h,t in zip(d['hit'],d['tried'])]
        p=[1-a[0],a[0]*(1-a[1]),a[0]*a[1]*(1-a[2]),a[0]*a[1]*a[2]]
        tok=sum(p[k]*(k+1) for k in range(4)); A=sum(p[k]*T[k+1] for k in range(4)); B=A+sum(p[k]*min(3,k+1) for k in range(4))*.76
        S[f!='fresh32.log'].append((tok*1000/A/r,tok*1000/B/r))
        print(f"{'notes ' if f=='fresh32.log' else 'answer'} {i:16s} raw {r:.0f} tok/step {tok:.2f}  A x{tok*1000/A/r:.2f}  B x{tok*1000/B/r:.2f}  step for 2x {tok*500/r:.2f} ms vs A {A:.2f} ms")
for n,s in zip(('notes','answers'),S): print(n,'mean A x%.2f B x%.2f'%tuple(sum(x)/len(s) for x in zip(*s)))
