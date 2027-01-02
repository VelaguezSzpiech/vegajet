"""pass2.py: Down by rows of tokens (down_toks) over the real draft mix 9/20/12/8/4 (2/3/4/5/6 rows). down_m6 and down_rows: straight line in the number of experts through
the simulated routes (z4, z11, z10: committed kernel), applied to EVERY real group of words and layer; down_toks does not depend on the experts. Three cases for its card time:
S as simulated, F plus the measured gap of the one-row kernel per launch (us), P times the measured gap (factor). IQ1_M and IQ2_XS the same way (expert counts of the IQ1_S layers)."""
import re,json,pickle,collections as C
import numpy as np
P=pickle.load(open('../tmp/routes.pkl','rb')); G={int(k):v for k,v in json.load(open('types.json')).items()}
rows={q['p']:[q['e'][l][0] for l in range(40)] for q in P if q['n']==1}
def pts(f,kind,arm):
    d=C.defaultdict(list)
    for n in f:
        for x in re.finditer(r'ROUTE (\d):\w+ experts=(\d+) rows=\d+ Down (\S+) (\w+) us=([\d.]+)',open(n).read()):
            if x[3]==kind and x[4]==arm: d[int(x[1])].append((int(x[2]),float(x[5])))
    return d
F={'iq1s':'z4.log','iq1m':'z11.log','iq2xs':'z10.log'}; X={(k,a):pts([f],k,a) for k,f in F.items() for a in ('m6','rows','toks')}
def line(d,m):
    q=sorted(set(d[m]))
    if len(q)>1: return np.polyfit(*zip(*q),1)
    k=np.mean([np.polyfit(*zip(*sorted(set(d[z]))),1)[0] for z in d if len(set(d[z]))>1]); return np.array([k,q[0][1]-k*q[0][0]])   # one point: mean slope of the others
tok={k:{m:float(np.mean([u for n,u in X[k,'toks'][m]])) for m in range(2,7)} for k in F}
fac={'iq1s':1.205,'iq1m':1.15,'iq2xs':1.255}; add={'iq1s':3.55,'iq1m':2.6,'iq2xs':5.3}
case={'S':lambda k,u:u,'F':lambda k,u:u+add[k],'P':lambda k,u:u*fac[k]}
L={k:[l for l in G if G[l]['ffn_down_exps']==t] for k,t in (('iq1s',19),('iq1m',29),('iq2xs',17))}; mix={2:9,3:20,4:12,5:8,6:4}; tot=C.Counter(); print({k:len(v) for k,v in L.items()})
for m in mix:
    ps=[p for p in rows if all(p+i in rows for i in range(m))]; n=np.array([len({e for i in range(m) for e in (rows[p+i][l] or [])}) for p in ps for l in L['iq1s']]); N=len(L['iq1s'])
    e={(k,a):np.polyval(line(X[k,a],m),n).mean() for k in F for a in ('m6','rows')}; r,o=e['iq1s','rows'],e['iq1s','m6']; typ={k:{m:e[k,'rows']} for k in ('iq1m','iq2xs')}
    s=f'{m} rows: IQ1_S per layer m6 {o:.1f} rows {r:.1f} toks {tok["iq1s"][m]:.1f}; IQ1_M rows {typ["iq1m"][m]:.1f} toks {tok["iq1m"][m]:.1f}; IQ2_XS rows {typ["iq2xs"][m]:.1f} toks {tok["iq2xs"][m]:.1f}'
    tot['down_rows at 2-5 instead of m6, IQ1_S']+=mix[m]*(N*(o-r) if m<6 else 0)
    for c,f in case.items():
        a=N*(r-f('iq1s',tok['iq1s'][m])); b=sum(len(L[k])*(typ[k][m]-f(k,tok[k][m])) for k in typ); bt=sum(len(L[k])*max(0,typ[k][m]-f(k,tok[k][m])) for k in typ)
        s+=f' | {c}: IQ1_S {a:.0f} typed {b:.0f}'; tot[c+' everywhere']+=mix[m]*(a+b); tot[c+' only where it wins']+=mix[m]*(max(0,a)+bt); tot[c+' IQ1_S only']+=mix[m]*max(0,a)
    print(s)
for k,v in tot.items(): print(f'mix: {k}: {v/53:.0f} us per pass')
