import collections,struct,statistics as st,sys
T='/srv/dev/projects/ds41-iq1m/clctx/work/traces/comb2.p1200.tsv'
C=collections.defaultdict(list); P=[]; steps=collections.defaultdict(set)
for l in open(T):
    p=l.rstrip('\n').split('\t')
    if p[0]=='C': C[p[2]].append((int(p[3]),int(p[4]),int(p[5]),int(p[6])))
    if p[0]=='P': P.append(p)
rate={c:(v[-1][3]-v[0][3])/(v[-1][2]-v[0][2])*1e3 if v[-1][2]!=v[0][2] else None for c,v in C.items()}
print('C sample',{c:v[:2] for c,v in C.items()}); print(rate)
agg=collections.defaultdict(list); st6=collections.Counter()
for p in P:
    n=p[4].split('@')[0]; 
    if not('q5k_m6' in n or 'q5k_gu_m6' in n or 'mixpair_m6' in n or 'q8_0_m6' in n): continue
    a=bytes.fromhex(p[-1]); gu='gu' in n
    r,c,m,g=struct.unpack('<4I',a[32:48] if gu else a[24:40])
    agg[p[2],n[13:],r,c,m,2 if gu else g].append((int(p[11])-int(p[10])))
    steps[m].add(p[1])
print({m:sorted(s)[:3]+[len(s)] for m,s in steps.items()})
for k,v in sorted(agg.items()):
    card,n,r,c,m,g=k; mac=r*c*g*m; u=st.median(v)
    print(card,n,r,c,'m',m,'g',g,'n/step',round(len(v)/len(steps[m]),1),'ticks',u,'us',u/25,'sum/step',round(sum(v)/25/len(steps[m])),'mac floor us',round(mac/3840/1725,1),'read1',round(r*c*g*176/256/842e3,1))
