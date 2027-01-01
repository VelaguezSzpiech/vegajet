import sys
sys.argv=['d','clmega/work/traces/mega15e-trace.tsv','1','3']
exec(open('clattn/work/dagbase.py').read().split("if __name__")[0]) if 0 else exec(open('clattn/work/dagbase.py').read().replace('\nmain()','\n#main()'))
import collections,statistics as st
A=collections.defaultdict(list); O={}
tot=collections.defaultdict(list)
for x in res:
    N,dep,pure,role,Q,T,first,ht,by=build(x)
    c=collections.Counter(); cn=collections.Counter()
    for k in N: c[k.r,k.part,k.n]+=pure[k]; cn[k.r,k.part,k.n]+=1
    for z in c: tot[z].append((cn[z],c[z]))
x=res[len(res)//2]
N,dep,pure,role,Q,T,first,ht,by=build(x)
for L in (7,12):
  t0=min(k.s for k in N if k.layer==L)
  for r in (0,1,2):
    print('layer',L,'card',r)
    for p in('chain','routed'):
      for k in by[r,L,p]: print('  %-6s %-30s %-12s s %7.1f e %7.1f pure %5.1f hdr %x'%(p,k.n[:30],role.get(k),k.s-t0,k.e-t0,pure[k],k.hdr))
print(len(res),'steps')
for z,v in sorted(tot.items(),key=lambda t:(t[0][0],-st.median(a[1] for a in t[1]))): print(z,round(st.median(a[0] for a in v)),round(st.median(a[1] for a in v)))
