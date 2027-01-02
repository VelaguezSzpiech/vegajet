"""tracecmp.py OLD.log NEW.log   slowest card per part and layer, summed over layers; and per card"""
import re,sys,collections
M=[]
for f in sys.argv[1:3]:
    m=collections.defaultdict(dict)
    for s in open(f,errors='replace'):
        if s.startswith('MRI layer='):
            d=dict(re.findall(r'(\w+)=(\S+)',s)); m[re.search(r'part=(.*?) card=',s).group(1),int(d['layer'])][int(d['card'])]=float(d['us'])
    M.append(m)
def tot(m,f):
    o=collections.Counter()
    for (p,l),v in m.items(): o[p]+=f(v)
    return o
P=[tot(m,lambda v:max(v.values())) for m in M]; C=[[tot(m,lambda v,c=c:v.get(c,0)) for c in range(3)] for m in M]
print(f'{"part":28}{"old":>7}{"new":>7}{"diff":>7}   diff per card 0 1 2')
for p in sorted(set(P[0])|set(P[1]),key=lambda p:-max(P[0][p],P[1][p])): print(f'{p:28}{P[0][p]:7.0f}{P[1][p]:7.0f}{P[1][p]-P[0][p]:7.0f}   ',*(f'{C[1][c][p]-C[0][c][p]:6.0f}' for c in range(3)))
print('SUM slowest',*(round(sum(q.values())) for q in P),' per card old',*(round(sum(C[0][c].values())) for c in range(3)),'new',*(round(sum(C[1][c].values())) for c in range(3)))
