import sys,collections
src=open('/srv/dev/projects/ds41-iq1m/clattn/work/dagbase.py').read().split("if __name__")[0]
rows,arm=sys.argv[2],sys.argv[3]; sys.argv=['d',sys.argv[1],rows,arm]; exec(src)
c=collections.Counter(); us=collections.Counter()
for x in res:
    Q=x[3]
    for r in Q:
        for k in Q[r]: c[r,k.n+(' R' if k.part=='routed' else '')]+=1; us[r,k.n+(' R' if k.part=='routed' else '')]+=(k.e-k.s) if k.s is not None else 0
n=len(res); names=sorted({q for _,q in c},key=lambda q:-sum(c[r,q] for r in(0,1,2)))
print('total',[round(sum(v for (r,_),v in c.items() if r==i)/n) for i in(0,1,2)])
for q in names[:45]: print(f'{q:42s}'+''.join(f'{c[r,q]/n:7.1f}' for r in(0,1,2)))
