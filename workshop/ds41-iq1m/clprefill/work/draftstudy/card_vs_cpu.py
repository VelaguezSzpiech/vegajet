"""Are the drafts made on the cards as good as the CPU reference? (1) words per step at fixed depth 5, same prompts, per log; (2) drafted words of the diagnosis arms (SPEC DRAFT lines) against the CPU's at the same place, while the text is the same."""
import re,glob; import numpy as np
from collections import defaultdict
z=np.load('/srv/dev/projects/ds41-iq1m/clprose/work/cache/all16.npz'); T={}
for k in z.files: n,f=k.split('/'); T.setdefault(n,{})[f]=z[k]
def cpu(n,N):
    t=T[n]; a=t['a']; A=np.cumprod(t['lin_id'][:,:,0]==t['ids'][a[:,None]+np.arange(1,6)],1).sum(1); i=s=0
    while i<min(N,len(A)): i+=1+A[i]; s+=1
    return i/s
G=defaultdict(list)
for f in sorted(glob.glob('/srv/dev/projects/ds41-iq1m/*/work/cards/*.log')):
    t=open(f,errors='replace').read(); L=f.split('/')[-4]+'/'+f.split('/')[-1][:-4]
    for m in re.finditer(r'^MEASURED SPEC (dspark-depth-5\S*) (\S+) prompt=(\d+) tokens=(\d+) steps=(\d+) .*?tok/step=([\d.]+)',t,re.M):
        if m[2] in T: G[m[2]].append((L,m[1][8:],int(m[4]),float(m[6]),int(m[3])))
for p,v in sorted(G.items()): print(p,'prompt words CPU',int(T[p]['p']),'card',v[0][4]); [print(f'   {l:32} {a:30} {n:4} words  card {x:.2f}  CPU {cpu(p,n):.2f}') for l,a,n,x,_ in v]
print()
for f in sorted(glob.glob('/srv/dev/projects/ds41-iq1m/*/work/cards/*.log')):
    cur=[]; 
    for l in open(f,errors='replace'):
        m=re.match(r'SPEC DRAFT pos=(\d+) .*?ids=([\d,]+) margins=([-\d.,naif]+)',l)
        if m: cur.append((int(m[1]),list(map(int,m[2].split(',')))))
        m=re.match(r'MEASURED SPEC (\S+) (\S+) prompt=',l)
        if m:
            if m[2] in T and cur:
                t=T[m[2]]; a0=int(t['a'][0]); q=[(p-a0,i) for p,i in cur if 0<=p-a0<len(t['a'])]; e=[np.array(i)==t['lin_id'][k,:,0] for k,i in q]
                if e: e=np.array(e); print(f.split('/')[-1],m[1],m[2],len(e),'drafts, word 1-5 equal to the CPU',e.mean(0).round(2))
            cur=[]
