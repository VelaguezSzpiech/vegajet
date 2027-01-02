"""pass4.py: whole passes from the card run gudeal2 (cards/gudeal2.log). gate/up IQ1_S: straight lines through the three MEASURED routes per row count (layer 7).
Down and Q1_0: only the middle route was measured; the simulated line in the number of experts is shifted so that it goes through it. down_toks: constant. Baseline VJ_IQ_M25_FAST=1."""
import re,io,contextlib,collections as C
import numpy as np
with contextlib.redirect_stdout(io.StringIO()): exec(open('pass3.py').read())
Y=C.defaultdict(dict); Z=C.defaultdict(list); sec=lay=''
for l in open('../cards/gudeal2.log'):
    if l.startswith('== '): sec,lay=l.split()[1],l.split()[-1]
    m=re.match(r'ROUTE (\d):(\w+) experts=(\d+) .*?(m6|rows|toks|deal_f32_iq1s) +us=([\d.]+) .*?different=(\d+)',l)
    if not m: continue
    assert m[6]=='0'; r,n,u=int(m[1]),int(m[3]),float(m[5]); a={'deal_f32_iq1s':'deal'}.get(m[4],m[4])
    if sec=='gu':
        if lay=='L7': Z[a,r].append((n,u))
    else: Y[{'L4':'iq1s','L11':'iq1m','L10':'iq2xs','L20':'q1'}[lay],a][r]=(n,u)
def cnt(m,Ls):
    ps=[p for p in rows if all(p+i in rows for i in range(m))]; return np.array([len({e for i in range(m) for e in (rows[p+i][l] or [])}) for p in ps for l in Ls])
def val(k,a,m,Ls):
    n=cnt(m,Ls)
    if k=='gu': return float(np.polyval(np.polyfit(*zip(*Z[a,m]),1),n).mean())
    c,u=Y[k,a][m]; s=0 if a=='toks' else np.polyfit(*zip(*X[k,a][m]),1)[0]; return float((u+s*(n-c)).mean())
t=C.Counter()
for m in mix:
    g=len(gate)*(val('gu','m6',m,gate)-val('gu','deal',m,gate)); q=len(q1)*(val('q1','m6',m,q1)-val('q1','rows',m,q1)) if m>=5 else 0
    v={(k,a):val(k,a,m,D[k]) for k in D for a in ('m6','rows','toks')}; ty=sum(4*(v[k,'m6']-v[k,'rows']) for k in ('iq1m','iq2xs')); k3={k:len(D[k])*(v[k,'rows']-v[k,'toks']) for k in D}; d=sum(k3.values()); w=sum(max(0,x) for x in k3.values()); sw=26*(v['iq1s','m6']-v['iq1s','rows']) if m<6 else 0
    print(f'{m} rows: gate/up IQ1_S {g:.0f}, Q1_0 {q:.0f}, typed m6->rows {ty:.0f}, toks '+' '.join(f'{k} {x:.0f}' for k,x in k3.items())+f' = {d:.0f}; bundle {g+q+ty+d:.0f}, toks only where it wins {g+q+ty+w:.0f}; M25 switch, Down IQ1_S {sw:.0f}')
    for k,x in (('gate/up IQ1_S',g),('Q1_0',q),('typed m6->rows',ty),('toks',d),('toks where it wins',w),('BUNDLE',g+q+ty+d),('BUNDLE, toks where it wins',g+q+ty+w),('M25 switch, Down IQ1_S (not counted)',sw)): t[k]+=mix[m]*x
for k,x in t.items(): print(f'mix: {k}: {x/53:.0f} us per pass, {x/93:.0f} per step over all 93')
