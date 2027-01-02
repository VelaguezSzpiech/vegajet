"""causes.py: why the routed experts are 2.78 ms per mean draft step above their floor (1,047,744 words), split by cause; us per mean step and card, all launches of a card in a row (serial: 2,800 = path gap 2,780).
Rows 1..6 weigh 40/10/25/16/4/5 %. Time today and floor per launch: ../expert_launches.log. Busy shares of arithmetic and local memory: simulator d6476e8ccf61, jsonl of the kernels of today on recorded routes.
Causes, in this order: weights read more than once for several rows | waves without work and stalls (time in which NEITHER arithmetic NOR local memory of the units is the full one) | decoding (the rest: busiest part minus floor)."""
import json,re,collections as C,sys
w={1:.40,2:.10,3:.25,4:.16,5:.04,6:.05}; NEXP={1:6,2:10.3,3:14.1,4:17.6,5:20.8,6:23.9}
B=C.defaultdict(list)
for f in ('n4','n10','n11','n20','r1-4','r1-10','r1-11','abl/base-gu','abl/base-q1','n7'):
    try: L=[json.loads(x) for x in open(f+'.jsonl') if x.startswith('{')]
    except FileNotFoundError: continue
    for q in L:
        cyc=q['us']*1725; B[q['name'].replace('vj_ds41_iq1m_','').replace('_f32','')].append((q['us'],q['alu']*1.06/60/cyc,q['lds']/60/cyc,q['dram_b']/560/cyc,q['alu'],q['groups']))
A={k:[sum(x[i]*x[0] for x in v)/sum(x[0] for x in v) for i in (1,2,3)] for k,v in B.items()}
if __name__=='__main__':
    for k,v in sorted(A.items()): print(f'{k:24s} arithmetic {v[0]:.2f} local {v[1]:.2f} card memory {v[2]:.2f}  launches {len(B[k])}')
    import os
    FL={'gu iq1s':'gu_deal_iq1s','dn iq1s':'down_toks_iq1s','dn iq1m':'down_toks_iq1m','dn iq2xs':'down_toks_iq2xs','gu q1_0':'gu_flat_q1_0'}
    ONE={'dn iq1s':'down_row1_iq1s','dn iq1m':'down_row1_iq1m','dn iq2xs':'down_row1_iq2xs'}
    P=C.defaultdict(C.Counter); 
    for x in re.finditer(r'^(\d) (\w+) (\S+) \| ([\d.]+) \| ([\d.]+) ([\d.]+) ([\d.]+)',open('../expert_launches.log').read(),re.M):
        m=int(x[1]); f=x[2]+' '+re.sub(r'^(m1|m6z|m6|row1_m6|row1|flat|rows)_','',x[3].split('_',1)[1]); n=float(x[4])*w[m]; v=float(x[5]); fl=float(x[6]); gap=v-fl
        k=(ONE if m==1 else FL).get(f); full=max(A[k][:2]) if k else None; name=f+(' 1 row' if m==1 else ' 2-6'); p=P[name]
        p['time']+=n*v; p['gap']+=n*gap; p['launches']+=n
        rep=1-NEXP[m]/(6*m) if x[2]=='dn' and 'q1_0' not in f and 'iq2xxs' not in f and m>1 else 0.
        FMA=3.7e5/7.56e5 if x[2]=='dn' else 0.      # share of the arithmetic that is products of the row itself: 368,640 of 756,000 wave instructions a token (DERIVED from the counts of n4)
        r=min(gap,v*rep*(1-FMA)); p['weights decoded again for another row']+=n*r
        if full is None: p['not simulated (no row kernel)']+=n*(gap-r); continue
        s=min(gap-r,v*(1-full)); p['units not full: stalls, waves without work, start']+=n*s; p['decoding and extra arithmetic']+=n*(gap-r-s)
    cols=['launches','time','gap','weights decoded again for another row','units not full: stalls, waves without work, start','decoding and extra arithmetic','not simulated (no row kernel)']
    T=C.Counter(); T2=C.Counter()
    print('\nus per mean step and card: '+' | '.join(cols))
    for k,p in sorted(P.items(),key=lambda q:-q[1]['gap']):
        print(f'{k:16s}',*(f'{p[c]:8.1f}' for c in cols)); T.update(p)
        if '2-6' in k: T2.update(p)
    for nm,t in (('rows 1 to 6',T),('rows 2 to 6',T2)): print(f'{nm:16s}',*(f'{t[c]:8.1f}' for c in cols))
    # bounds of structures, us per mean step; the gate keeps 0.641 of a claim (1,930 -> 1,237), so 1,000 left needs a claim of 1,560
    fill=C.Counter()
    for k,p in P.items():
        f=k.rsplit(' ',1)[0] if '2-6' in k else k[:-6]; kk=(FL if '2-6' in k else ONE).get(f)
        full=max(A[kk][:2]) if kk else .66                      # no row kernel: taken as full as gu_deal
        fill['2-6' if '2-6' in k else '1 row']+=max(0.,min(p['gap'],p['time']*(1-full/.82)))
    G=lambda u:f'{u:6.0f} -> {.641*u:5.0f} left after the gate'
    print('\nA weights of a shared expert decoded once in Down, products kept:            ',G(T2[cols[3]]))
    print('B every kernel as full as the fullest one we have (0.82, gu_m6): rows 2 to 6  ',G(fill['2-6']),'| all rows',G(sum(fill.values())))
    s=0; new={'dn iq2xxs':{2:43,3:60,4:75,5:91,6:107}}; q1={2:28,3:38,4:48,5:58,6:52}
    t={}
    for x in re.finditer(r'^(\d) (\w+) (\S+) \| ([\d.]+) \| ([\d.]+) ([\d.]+) ([\d.]+)',open('../expert_launches.log').read(),re.M):
        m=int(x[1]); 
        if m>1: t.setdefault((x[2]+' '+x[3].split('_')[-1] if 'q1_0' not in x[3] else x[2]+' q1_0',m),[]).append(float(x[4])*float(x[5]))
    c1=sum(w[m]*(sum(t['dn iq2xxs',m])-2*new['dn iq2xxs'][m]) for m in range(2,7)); c2=sum(w[m]*max(0,sum(t['dn q1_0',m])-4*q1[m]) for m in range(2,7)); c3=.2*sum(w[m]*sum(t['gu iq2xs',m]) for m in range(2,7))
    print(f'C row kernels for the formats without one: Down IQ2_XXS {c1:.0f} (times of down_toks IQ2_XS), Down Q1_0 {c2:.0f} (ESTIMATE), gate/up IQ2_XS {c3:.0f} (20 % as gu_deal):',G(c1+c2+c3))
    print('A+B+C, rows 2 to 6:',G(T2[cols[3]]+fill['2-6']+c1+c2+c3))
    print('LIMIT, rows 2 to 6: no unit ever idle, no weight decoded twice, formats without row kernel AT THE FLOOR, today\'s instructions per weight:',G(T2['gap']-T2[cols[5]]))
