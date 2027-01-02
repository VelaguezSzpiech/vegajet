import collections
M=collections.defaultdict(list);C={};P=collections.defaultdict(list)
for q in open('joint23.tsv'):
    v=q.rstrip('\n').split('\t')
    if v[0]=='M': M[int(v[1])].append((v[3],int(v[4])))
    elif v[0]=='C': C[int(v[1]),int(v[2])]=tuple(map(int,v[3:7]))
    elif v[4]!='BARRIER' and v[0]=='P': P[int(v[1]),int(v[2])].append((v[4][8:],int(v[10]),int(v[11])))
ph=collections.defaultdict(dict)
for l,m in M.items():
    for (a,t),(b,u) in zip(m,m[1:]): ph[l][a]=(t,u)
print({a:round(sum(ph[l][a][1]-ph[l][a][0] for l in ph if a in ph[l])/1e6,1) for a in ph[0]})
print('prepare per layer',[round((ph[l]['begin'][1]-ph[l]['begin'][0])/1e6,2) for l in sorted(ph)])
print("index per layer",[round((ph[l]["index"][1]-ph[l]["index"][0])/1e6,2) for l in sorted(ph)])
print('router per layer',[round((ph[l]['router'][1]-ph[l]['router'][0])/1e6,2) for l in sorted(ph)])
for a in ('begin','router'):
    K=[collections.Counter() for _ in range(3)]; busy=[0]*3; first=[0]*3; last=[0]*3
    for (l,r),p in P.items():
        g0,h0,g1,h1=C[l,r]; f=lambda g:h0+(g-g0)*(h1-h0)/(g1-g0); lo,hi=ph[l][a]; s=e=None
        for n,x,y in p:
            x,y=max(f(x),lo),min(f(y),hi)
            if y>x: K[r][n]+=y-x; busy[r]+=y-x; s=x if s is None else s; e=y
        if s: first[r]+=s-lo; last[r]+=hi-e
    print(a,'busy',[round(v/1e6,1) for v in busy],'before first',[round(v/1e6,1) for v in first],'after last',[round(v/1e6,1) for v in last])
    for n,_ in K[0].most_common(12): print('  ',n,[round(k[n]/1e6,1) for k in K])
