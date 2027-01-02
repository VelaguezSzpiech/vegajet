#!/usr/bin/env python3
"""press.py FILE.co kernel [min=48]: source lines (inline call site) whose instructions touch v>=min."""
import re,sys,subprocess,collections
co,k=sys.argv[1:3]; mn=int(sys.argv[3]) if len(sys.argv)>3 else 48
t=subprocess.run(['/srv/dev/opt/therock-7.12/lib/llvm/bin/llvm-objdump','-d','-l','--no-show-raw-insn','--disassemble-symbols='+k,co],capture_output=True,text=True).stdout
line='?';cnt=collections.OrderedDict()
for l in t.splitlines():
    if l.startswith(';'): line=l[2:].split('/')[-1]; continue
    m=0
    for a,b in re.findall(r'\bv\[?(\d+)(?::(\d+))?',l.split('//')[0]): m=max(m,int(b or a))
    if m>=mn: 
        c=cnt.setdefault(line,[0,0]); c[0]+=1; c[1]=max(c[1],m)
for l,(n,m) in cnt.items(): print('%5d max v%d  %s'%(n,m,l))
