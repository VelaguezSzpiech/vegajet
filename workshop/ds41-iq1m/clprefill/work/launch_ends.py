"""Fixed cost of a launch (start and empty end) from traced launches: T = a + b * groups, robust line (Theil-Sen) per kernel and grid.x.
python3 launch_ends.py FILE.tsv"""
import sys,statistics as st,random
from collections import defaultdict
D=defaultdict(list);random.seed(1)
for l in open(sys.argv[1]):
    x=l.rstrip('\n').split('\t')
    if x[0]!='P' or x[4]=='BARRIER' or len(x)<14:continue
    n=x[4].split('@')[0].replace('vj_ds41_tile_','')
    if n[:3] in('gu_','dn_','q5k','q8_','bf1','act','gat','sco','val'):
        D[n,int(x[5])].append((int(x[6])*max(1,int(x[12])),(int(x[11])-int(x[10]))/25,int(x[2])))
tot=defaultdict(float);out=[]
for (n,gx),v in D.items():
    s=[];w=v if len(v)<400 else random.sample(v,400)
    for i in range(len(w)):
        for j in range(i):
            if abs(w[i][0]-w[j][0])>=max(1,.15*max(w[i][0],w[j][0])):s.append((w[i][1]-w[j][1])/(w[i][0]-w[j][0]))
    if len(s)<20:continue
    b=st.median(s);a=st.median([t-b*k for k,t,_ in v]);res=st.median([abs(t-a-b*k) for k,t,_ in v]);c=len(v)/3
    out.append((a*c/1e3,n,gx,len(v),min(k for k,_,_ in v),max(k for k,_,_ in v),a,b,res,sum(t for _,t,_ in v)/3e3))
for q in sorted(out,reverse=True):print('%-14s gx %5d launches %5d jobs %3d-%3d  T = %6.1f + %6.2f n us (median error %.1f)  fixed part %.1f of %.1f ms per card and prompt'%(q[1],q[2],q[3],q[4],q[5],q[6],q[7],q[8],q[0],q[9]))
print('sum of the positive fixed parts, per card: %.0f ms'%sum(max(0,q[0]) for q in out))
