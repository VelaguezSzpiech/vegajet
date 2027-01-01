"""replay.py TRACE ARM   one draft pass with today's and with the p8 dense launches, replayed through the dependencies and queue order of a traced six-row step (clattn/work/dagbase.py).
Times: today = the traced launch itself, per layer and card. New = traced time x (p8 / today) MEASURED on card 0 (dqwhole1); cards 1 and 2: that ratio x simulated ratio of the shapes (pass2.ops).
Six rows, card 0: q_b shares its launch with the state mix today (mixpair_m6_q5); new = p8 q_b + a mix launch of its own, 9 us, counted one after the other.
2 to 5 rows: only a six-row trace exists. Dense launches scaled by their measured times; all other launches (a) as at six rows (b) shortened to step(m)/step(6), linear between 11.84 and 31.76 ms.
At 2 to 5 rows the mix is a launch of its own in both arms (mixpair needs exactly six rows), so it does not change."""
import sys,re,statistics as st,collections
sys.path.insert(0,'.'); trace,arm=sys.argv[1],sys.argv[2]; rows=6
import pass2 as P
from pass_ import SH,REAL,MIXED
R={(o,int(m)):(float(a),float(b)) for o,m,a,b in re.findall(r'MEASURED (\S+) rows=(\d) pairs=\d+ today=([\d.]+) .*? p8=([\d.]+) ',open('../cards/dqwhole1.log',errors='replace').read())}
sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/clattn/work'); sys.argv=['d',trace,'6',arm]
import dagbase as D
OPS=('q_b','o_a','o_b'); MIX=9.0
def ratio(op,m,c):
    s0,s=SH[0][op],SH[c][op]; a,b=R[op,m]; f=(P.sim(m,s)+P.ADD)/(P.sim(m,s0)+P.ADD) if c else 1
    now=P.T[op][m-2]*(P.SIX[c][op]/P.T[op][4]) if c else a; return b*f/now
def kinds(N,role):
    out={}; last=collections.defaultdict(list)
    for k in N:
        if role.get(k)=='q_b': out[k]='q_b'
        elif role.get(k)=='o_a o_b post' and k.n.startswith('dense_q5k'): last[k.r,k.layer].append(k)
    for v in last.values():
        v.sort(key=lambda k:k.s); assert len(v)==2,[x.n for x in v]; out[v[0]]='o_a'; out[v[1]]='o_b'
    return out
G=collections.defaultdict(list); chk=[]; seen=collections.defaultdict(list)
for x in D.res:
    N,dep,pure,role,Q,T,first,ht,by=D.build(x); kd=kinds(N,role); allq=lambda q,i:True
    assert len(kd)==360,len(kd)
    step=lambda p:D.span(N,dep,p,Q,first,allq)[0]+ht
    base=step(pure); chk.append((T,base))
    for k,o in kd.items(): seen[o,k.r].append(pure[k])
    for m in range(2,7):
        for how in ('a','b') if m<6 else ('a',):
            f=1 if how=='a' else (11.84+(31.76-11.84)*(m-1)/5)/31.76; old={k:v*f for k,v in pure.items()}; new=dict(old)
            for k,o in kd.items():
                t=pure[k]
                if m==6: old[k]=t; joint=o=='q_b' and k.r==0; new[k]=(t*54.6/MIXED)*ratio(o,6,0)+MIX if joint else t*ratio(o,6,k.r)
                else:
                    if o=='q_b' and k.r==0: t*=54.6/MIXED
                    q=R[o,m][0]/R[o,6][0]; old[k]=t*q; new[k]=t*q*ratio(o,m,k.r)
                    if o=='q_b' and k.r==0: old[k]+=MIX; new[k]+=MIX
            G[m,how].append(step(old)-step(new))
print(f'{len(chk)} steps: traced {st.mean(a for a,_ in chk):.0f} us, replay {st.mean(b for _,b in chk):.0f} us')
print('traced us per layer today:',{f'{o} card {r}':round(st.mean(seen[o,r]),1) for o in OPS for r in (0,1,2)},'| card 0 sum',round(sum(st.mean(seen[o,0]) for o in OPS),1))
for m in range(2,7): print(f'{m} rows saves','  '.join(f'({h}) {st.mean(G[m,h]):.0f}' for h in 'ab' if G[m,h]),'us per pass')
for h in 'ab': print(f'mix 9/20/12/8/4 ({h}): {sum(REAL[m]*st.mean(G[m,h if m<6 else "a"]) for m in REAL)/53:.0f} us per pass')
