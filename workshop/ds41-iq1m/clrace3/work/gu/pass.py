"""pass.py: whole passes from the forecasts. Time of a launch as a straight line in the number of experts, per row count, fitted to the simulated real routes (logs), applied to EVERY real
group of 2 to 6 consecutive words and every layer of the format. Mix of real draft passes: 9/20/12/8/4 with 2/3/4/5/6 rows and 40 one-row steps."""
import re,glob,json,pickle,collections as C
import numpy as np
P=pickle.load(open('../tmp/routes.pkl','rb')); G={int(k):v for k,v in json.load(open('types.json')).items()}
rows={q['p']:[q['e'][l][0] for l in range(40)] for q in P if q['n']==1}
T=C.defaultdict(lambda: C.defaultdict(list))
for f in ('f3.log','f4.log'):
    for x in re.finditer(r'ROUTE (\d):(\w+) experts=(\d+) shared=\d+ rows=\d+ (\S+) +us=([\d.]+)',open(f).read()): T[x[4].split(':')[0].replace('vj_ds41_iq1m_','')][int(x[1])].append((int(x[3]),float(x[5])))
D=C.defaultdict(lambda: C.defaultdict(list))
for f in ('d11.log','d10.log','q1.log','d11b.log','d10b.log','q2.log'):
    for x in re.finditer(r'ROUTE (\d):(\w+) experts=(\d+) rows=\d+ (.*?) (old|new) us=([\d.]+)',open(f).read()): D[x[4],x[5]][int(x[1])].append(float(x[6]))
gate=[l for l in G if G[l]['ffn_gate_exps']==19 and G[l]['ffn_down_exps']!=16]; m1=[l for l in G if G[l]['ffn_down_exps']==29]; xs=[l for l in G if G[l]['ffn_down_exps']==17]; q1=[l for l in G if G[l]['ffn_gate_exps']==41 and G[l]['ffn_down_exps'] not in (41,16)]
print('layers: gate/up IQ1_S',len(gate),'Down IQ1_M',len(m1),'Down IQ2_XS',len(xs),'gate/up Q1_0 with one launch',len(q1))
mix={2:9,3:20,4:12,5:8,6:4}; tot=C.Counter()
arms=[a for a in T if a!='m6']
for m in mix:
    base=np.polyfit(*zip(*T['m6'][m]),1); ps=[p for p in rows if all(p+i in rows for i in range(m))]
    n=[len({e for i in range(m) for e in (rows[p+i][l] or [])}) for p in ps for l in gate]; out=[]
    g={a:len(gate)*float(np.mean(np.polyval(base,n)-np.polyval(np.polyfit(*zip(*T[a][m]),1),n))) for a in arms}
    d=len(m1)*np.mean(np.subtract(D['Down iq1m','old'][m],D['Down iq1m','new'][m]))+len(xs)*np.mean(np.subtract(D['Down iq2xs','old'][m],D['Down iq2xs','new'][m]))
    q=len(q1)*np.mean(np.subtract(D['gate/up Q1_0','old'][m],D['gate/up Q1_0','new'][m])) if m>=5 else 0
    print(f'{m} rows: experts {np.mean(n):.1f}; gate/up today {len(gate)*np.mean(np.polyval(base,n)):.0f} us per pass; saved by '+', '.join(f'{a} {g[a]:.0f}' for a in arms)+f'; Down typed {d:.0f}; Q1_0 {q:.0f}; gu_deal + Down + Q1_0 = {g["gu_deal_f32_iq1s"]+d+q:.0f} us')
    for a in arms: tot[a]+=mix[m]*(g[a]+d+q); tot[a+' alone']+=mix[m]*g[a]
for a in tot: print(f'real mix: {a}: {tot[a]/53:.0f} us per pass with 2 to 6 rows, {tot[a]/93:.0f} us per step over all 93')
