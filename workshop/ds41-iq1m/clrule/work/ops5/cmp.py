import re
P=re.compile(r'MEASURED (.*? fma)\s+([\d.]+) us .*?([\d.]+) lines')
def rd(f): return {re.sub(r' +',' ',m[1]):(float(m[2]),float(m[3])) for l in open(f) if (m:=P.search(l))}
import sys
a,b=rd('cards/ops5.log'),rd(sys.argv[1] if len(sys.argv)>1 else 'ops5/sim.log')
print('%-46s %9s %9s %6s  %s'%('','card us','sim us','ratio','card lines/cycle (whole card)  cycles per line and cache'))
for k,(u,l) in a.items():
    s=b.get(k,(0,0))[0]; n=24 if '60 groups' in k else 1; c=n/l if l else 0; print('%-46s %9.2f %9.2f %6.2f  %6.2f %8.1f'%(k,u,s,s/u,l,c))
