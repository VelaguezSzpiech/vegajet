"""slack.py TRACE: per card and layer of real steps, what lies between the arrival of the expert input and the first routed expert, and how long the cards wait. Ticks 40 ns (25 MHz, checked against the host marks)."""
import sys,collections,statistics as st
steps=collections.defaultdict(lambda:collections.defaultdict(list)); rows={}
for x in open(sys.argv[1]):
    f=x.rstrip('\n').split('\t')
    if f[0]=='P': steps[int(f[1])][int(f[2])].append((int(f[10]),int(f[11]),f[4].split('@')[0].replace('vj_ds41_iq1m_','')))
    elif f[0]=='M': rows[int(f[1])]=int(f[2])
med=lambda v:st.median(v) if v else float('nan')
for n in (1,2,3,6):
    S=[s for s in steps if rows.get(s)==n]
    if not S: continue
    print(f'== {n} rows, {len(S)} steps')
    for r in (0,1,2):
        name=collections.defaultdict(list); wait=[]; gap=[]; idle=[]
        for s in S:
            K=sorted(steps[s][r]); w=collections.Counter(); tot=0
            for i,(a,b,k) in enumerate(K):
                w[k]+=(b-a)/25
            for k,v in w.items(): name[k].append(v)
            e=K[0][0]; g=0
            for a,b,k in K:
                if a>e and a-e<25000: g+=(a-e)/25
                e=max(e,b)
            idle.append(g)
        top=sorted(name.items(),key=lambda t:-med(t[1]))
        print(f' card {r}: no kernel at all {med(idle):.0f} us per step | '+', '.join(f'{k} {med(v):.0f}' for k,v in top if 'wait' in k or 'bf16' in k or 'router' in k or 'gtt_pub' in k)[:260])
    # layer view: window from the end of the wait for the expert input to the last kernel before the next wait
    for r in (1,2):
        seq=collections.Counter(); 
        for s in S[:3]:
            K=sorted(steps[s][r]); w=[i for i,k in enumerate(K) if 'wait' in k[2]]
        i=w[len(w)//2]; print(f'  card {r} sample: '+' | '.join(f'{k} {(a-K[i][0])/25:.0f}-{(b-K[i][0])/25:.0f}' for a,b,k in K[i:i+16]))
