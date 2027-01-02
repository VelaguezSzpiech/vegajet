import collections,sys
M=collections.defaultdict(list);C={};P=collections.defaultdict(list);rows={}
for q in open('/srv/dev/projects/ds41-iq1m/clpipe/work/fa24.tsv'):
    v=q.rstrip('\n').split('\t')
    if v[0]=='M': M[int(v[1])].append((v[3],int(v[4])));rows[int(v[1])]=v[2]
    elif v[0]=='C': C[int(v[1]),int(v[2])]=tuple(map(int,v[3:7]))
    elif v[0] in 'PA' and v[4]!='BARRIER' and v[4].startswith('vj'): P[int(v[1]),int(v[2])].append((v[0]+v[4][13:],int(v[10]),int(v[11])))
print(len(M),'layers rows',set(rows.values()),[a for a,_ in M[5]])
T=collections.Counter()
for l,m in M.items():
    for (a,t),(b,u) in zip(m,m[1:]): T[a]+=u-t
print({a:round(v/1e6,1) for a,v in T.items()})
per=lambda a:[round(sum(u-t for (x,t),(_,u) in zip(M[l],M[l][1:]) if x==a)/1e6,2) for l in sorted(M)]
for a in ('begin','index','router'): print(a,per(a))
for l in (5,25):
  for r in (0,):
    m=dict(M[l]); lo=m['router']-1.0e6; hi=m['experts']+3e6; g0,h0,g1,h1=C[l,r]
    print('layer',l,'card',r,'router phase 0 ..',round((m['experts']-m['router'])/1e6,2))
    for n,x,y in sorted(P[l,r],key=lambda p:p[1]):
        x,y=[h0+(g-g0)*(h1-h0)/(g1-g0) for g in (x,y)]
        if y>lo and x<hi and y-x>4e4: print('  %-18s %.2f-%.2f'%(n,(x-m['router'])/1e6,(y-m['router'])/1e6))
