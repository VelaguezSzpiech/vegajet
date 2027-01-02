# idx_pass.py TRACE: cuts the trace into passes (flow_begin_m6 on card 0) and prints for each kind of pass (rows, keys) the index time on card 0 as intervals on the clock
import sys,collections,struct,statistics as st
T=[]
for l in open(sys.argv[1]):
    t=l.rstrip('\n').split('\t')
    if t[0]=='P' and int(t[11]) and t[2]=='0': T.append((int(t[10]),int(t[11]),t[4].replace('vj_ds41_iq1m_','').split('@')[0],int(t[1]),t[5],t[6],bytes.fromhex(t[-1])))
T.sort(); P=[]
for x in T:
    if x[2]=='flow_begin_m6' or not P: P.append([])
    P[-1].append(x)
K=('wave_score','radix','select','cut_','long_sel','idx_q')
G=collections.defaultdict(list)
for p in P:
    m=6 if any(x[2]=='csa_m6_f32_t3' for x in p) else 1 if any(x[2]=='csa_m1_f32' for x in p) else 0
    n=0
    for x in p:
        if x[2].startswith('wave_score'): n=max(n,struct.unpack_from('<I',x[6],32)[0])
    c=collections.defaultdict(lambda:[0,0.])
    for a,x in enumerate(p):
        if any(k in x[2] for k in K): c[x[2]][0]+=1; c[x[2]][1]+=(x[1]-x[0])/25
        # waits for the other cards between pack and merge belong to the selection
        if x[2]=='p2p_wait_m6' and a+1<len(p) and p[a+1][2]=='cut_merge': c['wait before cut_merge'][0]+=1; c['wait before cut_merge'][1]+=(x[1]-x[0])/25
    G[(p[0][3]//1000,m,n)].append((c,(p[-1][1]-p[0][0])/25))
for g in sorted(G):
    v=G[g]; print('arm %d rows %d keys %d: passes %d, card 0 span %.0f us'%(*g,len(v),st.median(x[1] for x in v)))
    ks=sorted({k for x in v for k in x[0]}); tot=0
    for k in ks:
        q=st.median(x[0][k][1] for x in v); tot+=q; print('   %-24s %3d %7.0f us'%(k,st.median(x[0][k][0] for x in v),q))
    print('   total %.0f us'%tot)
