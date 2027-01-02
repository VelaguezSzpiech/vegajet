#!/usr/bin/env python3
"""prof.py TL ASM GROUP: time of one wave per stretch of code between branches/barriers, with visits and waiting at s_waitcnt."""
import sys,re,collections
A=[];
for l in open(sys.argv[2]):
    m=re.search(r'^\s+(\S+)(.*?)//\s*([0-9A-F]+):',l)
    if m: A.append((int(m[3],16),m[1],m[2].strip()))
g=int(sys.argv[3]); ev=[tuple(l.split()) for l in open(sys.argv[1])]; ev=[(int(p,16),int(t),int(n)) for q,p,t,n in ev if int(q)==g]
off={}; base=None
idx={a:i for i,(a,_,_) in enumerate(A)}
P=sorted({p for p,_,_ in ev}); d=0
if P[0] not in idx: d=min(idx)-P[0]
elif int(sys.argv[4]) if len(sys.argv)>4 else 0: d=int(sys.argv[4])
seg=[]; cur=None
for k,(p,t,n) in enumerate(ev):
    i=idx.get(p+d); te=ev[k+1][1] if k+1<len(ev) else n
    if cur is None or i is None or cur['last']+1!=i: cur=dict(a=i,last=i,t=t,wait=0,n=0,valu=0); seg.append(cur)
    cur['last']=i; cur['e']=te; cur['n']+=1; op=A[i][1] if i is not None else '?'
    if op.startswith(('s_waitcnt','s_barrier')): cur['wait']+=te-t-4
    if op.startswith('v_'): cur['valu']+=1
S=collections.OrderedDict()
for s in seg:
    x=S.setdefault((s['a'],s['last']),[0,0,0,0,0,s['t']]); x[0]+=1; x[1]+=s['e']-s['t']; x[2]+=s['wait']; x[3]+=s['n']; x[4]+=s['valu']
print('total',ev[-1][2]-ev[0][1],'cycles; start',ev[0][1])
for (a,b),x in S.items():
    if x[1]>60: print(f'line {a}-{b} first at {x[5]:6d}: visits {x[0]:3d} cycles {x[1]:6d} wait {x[2]:6d} instr {x[3]:5d} valu {x[4]:5d}  {A[a][1]} .. {A[b][1]} {A[b][2][:30]}')
