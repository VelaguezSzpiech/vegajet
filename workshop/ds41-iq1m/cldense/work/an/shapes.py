import collections,struct,statistics as st,sys
T='/srv/dev/projects/ds41-iq1m/clmega/work/traces/mega12-trace-p1200.tsv'
C={}
for l in open(T):
    if l[0]=='C':
        c=l.split('\t'); C[c[1],c[2]]=(int(c[5])-int(c[3]))/(int(c[6])-int(c[4]))*1e3
print('ticks per us',{k:round(v,3) for k,v in list(C.items())[:4]})
agg=collections.defaultdict(list)
for l in open(T):
    if l[0]!='P': continue
    p=l.rstrip('\n').split('\t'); n=p[4].split('@')[0]
    if not('dense_q5k' in n or 'mixpair_qa' in n or 'mixpair_gu' in n): continue
    if 'm6' in n.replace('iq1m',''): continue
    a=bytes.fromhex(p[-1]); gu='gu' in n
    r,c,m,g=struct.unpack('<4I',a[32:48] if gu else a[24:40])
    if m!=1: continue
    if gu: g=2
    agg[p[2],n[13:],r,c,g].append((int(p[11])-int(p[10]))/25.0)
tot=collections.Counter()
print('card kernel rows cols grp n us MB GB/s  floor842')
for k,v in sorted(agg.items()):
    card,n,r,c,g=k; mb=r*c*g*176/256/1e6; u=st.median(v); per=len(v)/8
    tot[card,'us']+=u*per; tot[card,'fl']+=mb*per/842e3*1e6; tot[card,'n']+=per; tot[card,'MB']+=mb*per
    print(card,n,r,c,g,per,round(u,2),round(mb,2),round(mb/u*1e3),round(mb/842e3*1e6,2))
print({k:round(v) for k,v in tot.items()})
