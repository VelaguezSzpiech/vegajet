# idx_rows.py TRACE: index kernels (scan, selection, hand-over): median us and launches per step, by arm, rows of the step, card; then per source layer the span on the clock
import sys,collections,statistics as st
KEY=('wave_score','radix','select','cut_','long_sel','idx','digit','hist','ikey')
T=collections.defaultdict(list)
for l in open(sys.argv[1]):
    t=l.rstrip('\n').split('\t')
    if t[0]=='P' and int(t[11]): T[int(t[1])].append(t)
R=collections.defaultdict(lambda: collections.defaultdict(list))
for s,ts in T.items():
    m=6 if any('csa_m6_f32_t3' in t[4] for t in ts) else 1 if any('csa_m1' in t[4] for t in ts) else 0
    c=collections.defaultdict(list)
    for t in ts:
        k=t[4].replace('vj_ds41_iq1m_','').split('@')[0]
        if any(x in k for x in KEY): c[(t[2],k,t[5],t[6])].append((int(t[11])-int(t[10]))/25)
    R[(s//1000,m)]['steps'].append(s)
    for k,v in c.items(): R[(s//1000,m)][k].append((len(v),sum(v),v))
for a in sorted(R):
    print('ARM %d rows %d steps %d'%(a[0],a[1],len(R[a].pop('steps'))))
    for k in sorted(R[a]):
        x=R[a][k]; print('  card %s %-28s grid %7s x%-3s launches %3d sum %7.0f us  each'%(k+(st.median(y[0] for y in x),st.median(y[1] for y in x))),' '.join('%.0f'%st.median(z) for z in list(zip(*[y[2] for y in x]))[:8]))
