"""pass3.py: the whole bundle with the corrected simulator (logs n7 gate/up IQ1_S, n4/n11/n10 Down IQ1_S/IQ1_M/IQ2_XS, n20 gate/up Q1_0; committed kernels of m20dt).
Baseline: VJ_IQ_M25_FAST=1 in both arms, so Down IQ1_S = down_rows, Down IQ1_M/IQ2_XS = down_m6. Straight lines in the number of experts, applied to every real group of words.
Cases for the card time of down_toks: S as simulated, F plus the MEASURED gap of down_row1 per launch, P times that gap (then only where it wins against down_rows)."""
import re,json,pickle,collections as C
import numpy as np
P=pickle.load(open('../tmp/routes.pkl','rb')); G={int(k):v for k,v in json.load(open('types.json')).items()}
rows={q['p']:[q['e'][l][0] for l in range(40)] for q in P if q['n']==1}
X=C.defaultdict(lambda: C.defaultdict(list))
for f,k in (('n7.log','gu'),('n4.log','iq1s'),('n11.log','iq1m'),('n10.log','iq2xs'),('n20.log','q1')):
    for x in re.finditer(r'ROUTE (\d):\w+ experts=(\d+) .*? ?(m6|rows|toks|old|new|vj_ds41_iq1m_gu_deal_f32_iq1s) +us=([\d.]+) .*?different=(\d+)',open(f).read()): assert x[5]=='0'; X[k,x[3].replace('vj_ds41_iq1m_gu_deal_f32_iq1s','deal')][int(x[1])].append((int(x[2]),float(x[4])))
t=lambda l,k: G[l]['ffn_%s_exps'%k]
gate=[l for l in G if t(l,'gate')==19 and t(l,'down')!=16]; q1=[l for l in G if t(l,'gate')==41 and t(l,'down') not in (41,16)]
D={k:[l for l in G if t(l,'down')==v] for k,v in (('iq1s',19),('iq1m',29),('iq2xs',17))}; print('layers: gate/up IQ1_S',len(gate),'Q1_0',len(q1),'Down',{k:len(v) for k,v in D.items()})
R1=[float(re.search(r"down_row1_f32_\w+ +\d+ +\d+ +([\d.]+)",open(f"r1-{n}.log").read())[1]) for n in (4,11,10)]
fac={'iq1s':20.8/R1[0],'iq1m':19.9/R1[1],'iq2xs':25.8/R1[2]}; add={"iq1s":20.8-R1[0],"iq1m":19.9-R1[1],"iq2xs":25.8-R1[2]}
print('down_row1 simulated',R1,'factor',{k:round(v,3) for k,v in fac.items()},'gap us',{k:round(v,2) for k,v in add.items()})
case={'S':lambda k,u:u,'F':lambda k,u:u+add[k],'P':lambda k,u:u*fac[k]}; mix={2:9,3:20,4:12,5:8,6:4}; tot=C.Counter()
def avg(key,m,Ls):
    ps=[p for p in rows if all(p+i in rows for i in range(m))]; n=np.array([len({e for i in range(m) for e in (rows[p+i][l] or [])}) for p in ps for l in Ls])
    return float(np.polyval(np.polyfit(*zip(*X[key][m]),1),n).mean())
for m in mix:
    gu=len(gate)*(avg(('gu','m6'),m,gate)-avg(('gu','deal'),m,gate)); q=len(q1)*(avg(('q1','m6'),m,q1)-avg(('q1','rows'),m,q1)) if m>=5 else 0.
    a={(k,v):avg((k,v),m,D[k]) for k in D for v in ('m6','rows','toks')}; ty=sum(len(D[k])*(a[k,'m6']-a[k,'rows']) for k in ('iq1m','iq2xs')); sw=len(D['iq1s'])*(a['iq1s','m6']-a['iq1s','rows']) if m<6 else 0.
    s=f'{m} rows: gate/up IQ1_S {gu:.0f}, Q1_0 {q:.0f}, Down typed m6->rows {ty:.0f}; IQ1_S per layer '+' '.join(f'{v} {a["iq1s",v]:.1f}' for v in ('m6','rows','toks'))
    for c,f in case.items():
        d=sum(len(D[k])*(a[k,'rows']-f(k,a[k,'toks'])) for k in D); w=sum(len(D[k])*max(0,a[k,'rows']-f(k,a[k,'toks'])) for k in D); s+=f' | {c} toks {d:.0f} bundle {gu+q+ty+d:.0f}'
        tot[c+' toks against rows']+=mix[m]*d; tot[c+' toks where it wins']+=mix[m]*w; tot[c+' BUNDLE']+=mix[m]*(gu+q+ty+d); tot[c+' BUNDLE where toks wins']+=mix[m]*(gu+q+ty+w)
    tot['old bundle without toks']+=mix[m]*(gu+q+ty); tot['gate/up IQ1_S alone']+=mix[m]*gu; tot['VJ_IQ_M25_FAST: Down IQ1_S m6 to rows, NOT counted']+=mix[m]*sw; print(s)
for k,v in tot.items(): print(f'mix: {k}: {v/53:.0f} us per pass')
