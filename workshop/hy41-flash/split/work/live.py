#!/usr/bin/env python3
# live.py FILE.isa   VGPRs alive per line (straight-line estimate), to find where the pressure is
import re,sys
L=[re.sub(r'//.*','',x).strip() for x in open(sys.argv[1]) if x.startswith('\t')]
def regs(t):
    r=set()
    for a,b,c in re.findall(r'\bv(\d+)\b|v\[(\d+):(\d+)\]',t).__iter__() if False else [(m.group(1),m.group(2),m.group(3)) for m in re.finditer(r'\bv(\d+)\b|\bv\[(\d+):(\d+)\]',t)]:
        r|= {int(a)} if a else set(range(int(b),int(c)+1))
    return r
live=set(); out=[]
for i in range(len(L)-1,-1,-1):
    x=L[i]; op,_,rest=x.partition(' '); parts=rest.split(',')
    store='store' in op or 'ds_write' in op or op.startswith('v_cmp') or 'readlane' in op or 'readfirst' in op
    d=set() if store else regs(parts[0]); u=regs(rest if store else ','.join(parts[1:]))
    if 'dot2' in op or 'PRESERVE' in x or 'mac' in op: u|=d
    if not ('PRESERVE' in x): live-=d
    live|=u; out.append((len(live),i,x,sorted(live)))
out.reverse()
step=int(sys.argv[2]) if len(sys.argv)>2 else 40
for k in range(0,len(out),step):
    m=max(out[k:k+step]); print(m[1],m[0],m[2][:80])
