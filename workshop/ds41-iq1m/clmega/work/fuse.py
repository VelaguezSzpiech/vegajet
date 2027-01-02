# fuse.py TRACE: routed launches of one-row steps on card 0: count per step and fixed cost per launch (line through time against work-groups), in us
import sys,collections
import statistics as st
R=[l.rstrip('\n').split('\t') for l in open(sys.argv[1])]
D=collections.defaultdict(list); steps=set()
for r in R:
    if r[0]!='P' or r[2]!='0' or not r[4].count('@'): continue
    n=r[4].split('@')[0].replace('vj_ds41_iq1m_','')
    if r[1] in ('0',): pass
    if not (n.startswith('gu_') or n.startswith('down_')): continue
    D[n].append((int(r[5])*int(r[6])//max(1,int(r[7])),(int(r[11])-int(r[10]))*0.04,r[1],r[5]+'x'+r[6])); steps.add(r[1])
tot=0
for n,v in sorted(D.items()):
    x=[a for a,*_ in v]; y=[b for _,b,*_ in v]; mx,my=st.mean(x),st.mean(y); sx=sum((a-mx)**2 for a in x)
    b=sum((a-mx)*(c-my) for a,c in zip(x,y))/sx if sx else 0; a=my-b*mx
    print(f'{n:28s} launches {len(v):5d} mean {my:6.1f} us, groups {min(x)}..{max(x)}, fixed {a:6.1f} us', 'one size only' if not sx else '', sorted(collections.Counter(q[3] for q in v).items(),key=lambda t:-t[1])[:4])
