import sys
exec(open('analyze.py').read().split('for (n,m)')[0])
for (n,m),x in d.items():
 b=statistics.mean([x[-1][0],x[-2][0]])
 c=min([(v[0],k)for k,v in x.items()if k>=0 and not v[1]]or[(9999,-1)])
 print(n[6:15],n.count('_'),m,round(b,2),c, 'router tests '+str([x[i] for i in range(12,17)]) if 12 in x else '', '*' if c[0]<b else '')
