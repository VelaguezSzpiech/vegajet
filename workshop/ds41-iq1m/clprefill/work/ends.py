"""End of every phase: per layer the end of the last card's last launch to the mark, and spread between cards: python3 ends.py FILE.tsv"""
import sys
from collections import defaultdict
P=defaultdict(list);C={};M=defaultdict(list)
for l in open(sys.argv[1]):
    t,s,r,*a=l.split()
    if t=='P' and a[1]!='BARRIER':P[int(s),int(r)].append((int(a[7]),int(a[8]),a[1].replace('vj_ds41_tile_','')))
    elif t=='C':C[int(s),int(r)]=tuple(map(int,a))
    elif t=='M':M[int(s)].append((a[0],int(a[1])))
S=defaultdict(lambda:[0.,0.,0.,0.,0])
for s,m in M.items():
    Q=[]
    for r in range(3):
        g0,h0,g1,h1=C[s,r];k=(h1-h0)/(g1-g0);Q.append([(h0+(x-g0)*k,h0+(y-g0)*k,n) for x,y,n in P[s,r]])
    for (ph,a),(_,b) in zip(m,m[1:]):
        if ph=='end':continue
        en=[max([y for x,y,n in q if x<b and y<=b+3e5] or [a]) for q in Q];st=[min([x for x,y,n in q if x>=a] or [b]) for q in Q]
        z=S[ph];z[0]+=(b-max(en))/1e6;z[1]+=(max(en)-min(en))/1e6;z[2]+=(min(st)-a)/1e6;z[3]+=(max(st)-min(st))/1e6;z[4]+=1
print('phase: ms over the prompt: last card done -> mark | first card done -> last card done | mark -> first launch | first -> last card starts')
for p,z in S.items():print('%-10s %6.1f | %6.1f | %6.1f | %6.1f'%(p,*z[:4]))
