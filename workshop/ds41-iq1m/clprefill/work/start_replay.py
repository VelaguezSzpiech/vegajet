"""Start of the experts phase replayed on the traced times of every layer: python3 start_replay.py FILE.tsv"""
import sys
from collections import defaultdict
P=defaultdict(list);C={};M=defaultdict(dict)
for l in open(sys.argv[1]):
    t,s,r,*a=l.split()
    if t=='P' and a[1]!='BARRIER':P[int(s),int(r)].append((a[1].replace('vj_ds41_tile_',''),int(a[2])*int(a[3]),int(a[7]),int(a[8])))
    elif t=='C':C[int(s),int(r)]=tuple(map(int,a))
    elif t=='M':M[int(s)][a[0]]=int(a[1])
now=new=new2=gap=0
for s,m in M.items():
    S=[];E=[];E2=[]
    for r in range(3):
        g0,h0,g1,h1=C[s,r];k=(h1-h0)/(g1-g0);q=[(n,x,(h0+(a-g0)*k-m['router'])/1e6,(h0+(b-g0)*k-m['router'])/1e6) for n,x,a,b in P[s,r]]
        i=next(j for j,z in enumerate(q) if z[0]=='gu_q5k_k16' and z[2]>0)
        c=[z for z in q[:i] if z[0]=='copy' and z[1]>200000 and z[3]>0][-2:]
        cs=min(z[2] for z in c);ce=max(z[3] for z in c);gu=q[i];dn=next(z for z in q[i:] if z[0]=='dn_q5k_k16')
        S.append(next(z for z in q[q.index(dn):] if z[0]=='copy' and z[1]>256)[2]);E.append(dn[3]);E2.append(cs+max(ce-cs,gu[3]-gu[2])+dn[3]-gu[3])
    now+=max(S);host=max(S)-max(E);gap+=host;new+=max(E2)+host;new2+=max(E2)+min(host,.1)
print(f'DERIVED start of the routed batch after the router mark, 40 layers: now {now:.1f} ms, x push beside the own shared expert {new:.1f}, host tables before the wait as well {new2:.1f}; host gap now {gap:.1f}')
