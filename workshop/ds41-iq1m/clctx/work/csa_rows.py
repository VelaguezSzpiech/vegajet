# csa_rows.py TRACE...: attention core (csa_*) and union launches: median us per launch, per card, per layer position (38 launches a step), by row count and arm
import sys,collections,statistics as st
for f in sys.argv[1:]:
    S={};
    for l in open(f):
        t=l.rstrip('\n').split('\t')
        if t[0] in 'MC': continue
        k=t[4].replace('vj_ds41_iq1m_','').split('@')[0]
        if ('csa_m' in k or 'union' in k) and int(t[11]): S.setdefault((t[0],int(t[1]),int(t[2])) if not t[0].isdigit() else (int(t[0]),int(t[1])),[]).append(t)
    if len(sys.argv)==2 and not S: print('none')
    print(f, 'steps', len(S)); K=collections.defaultdict(lambda: collections.defaultdict(list))
    for c,ts in S.items():
        n=collections.Counter()
        for t in ts:
            k=t[4].replace('vj_ds41_iq1m_',''); r=t[2]; i=n[(r,k)]; n[(r,k)]+=1; K[(c[0]//1000 if isinstance(c[0],int) else c[1]//1000,c[1] if isinstance(c[0],int) else c[2],r,k)][i].append((int(t[11])-int(t[10]))/25)
    for key in sorted(K,key=str):
        v=[st.median(K[key][i]) for i in sorted(K[key])]; print(key,'launches',len(v),'sum %.0f'%sum(v),' '.join('%.0f'%x for x in v))
