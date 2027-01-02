import sys,collections,statistics
d=collections.defaultdict(dict)
for line in open(sys.argv[1]):
 if line.startswith("group_"):
  name,m,i,us,bad,w=line.split()
  d[name,int(m)][int(i)]=float(us),int(bad)
assert len(d)==40
for (n,m),x in d.items():
 b=statistics.mean([x[-1][0],x[-2][0]])
 c=min((v[0],k)for k,v in x.items()if k>=0 and not v[1])
 print(m,n[6:23],round(b,2),c,round(c[0]/b,2),sum(z[1] for z in x.values()))
