# Forecast of the RAM waits of the real T1 run (never used for the fit) against the measured waits.
import json,re,sys
sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/gate/math_engine')
from engine import ram_tier as rt, registry
R0='/srv/dev/projects/ds41-iq1m/'; S,_=registry.load_ram('ds41_iq1m_tp3')
P=[[] for _ in range(40)]
for x in open(R0+'astra/work/h275.place'):
    l,e,_,hot=map(int,x.split())
    if hot: P[l].append(e)
print('experts on cards per layer',set(map(len,P)))
R=[[] for _ in range(8)]
for x in open(R0+'main/work/t1/real1/trace'):
    t,l,*ids=map(int,x.split()); R[t].append(ids)
json.dump(dict(placement=P,routes=R,source='T1 real run 2026-12-23, 8 tokens'),open(R0+'main/work/iron/t1_trace.json','w'))
M=[(int(b),int(w)/1e3) for b,w in re.findall(r'pos=\d+ greedy=\d+ requests=\d+ bytes=(\d+) wait_ns=(\d+)',open(R0+'main/work/t1/t1.log').read())]
hot=[set(p) for p in P]; eb=S['expert_bytes_by_layer']
for t,(b,w) in enumerate(M):
    r=rt.replay(S,dict(placement=P,routes=[R[t]])); by=sum(eb[l]*sum(e not in hot[l] for e in R[t][l]) for l in range(40)); k=sum(e not in hot[l] for l in range(40) for e in R[t][l]); f=r['copy_us_mean']
    print(f'pos {t}: RAM experts {k:3d}, needed {by/1e6:6.1f} MB, copied {b/1e6:6.1f} MB | forecast {f/1e3:6.2f} ms, measured {w/1e3:6.2f} ms | GB/s measured {b/w/1e3:.1f}, forecast {by/f/1e3:.1f}')
