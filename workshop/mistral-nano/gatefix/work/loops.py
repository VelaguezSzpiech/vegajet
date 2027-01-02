#!/usr/bin/env python3
"""loops.py FILE.s|FILE.co kernel: every backward branch: loop length and class counts (order of code)."""
import re,sys,subprocess,collections

sys.path.insert(0,'.')
import importlib.util
sp=importlib.util.spec_from_file_location('st','stat.py'); st=importlib.util.module_from_spec(sp); sp.loader.exec_module(st)
co,k=sys.argv[1:3]
t=subprocess.run(['/srv/dev/opt/therock-7.12/lib/llvm/bin/llvm-objdump','-d','--no-show-raw-insn','--disassemble-symbols='+k,co],capture_output=True,text=True).stdout
I=[];at={}
for l in t.splitlines():
    if not l.startswith('\t'): continue
    a,_,c=l.partition('//'); pc=int(re.match(r'\s*([0-9A-F]+)',c)[1],16); at[pc]=len(I); I.append((pc,a.split()))
L=[]
for i,(pc,a) in enumerate(I):
    if a[0].startswith(('s_cbranch','s_branch')):
        v=int(a[1]); v-=65536 if v>32767 else 0
        if v<0: L.append((at[pc+4+4*v],i))
print('%-14s'%'loop'+' '.join('%7s'%c for c in st.C))
for s,e in sorted(L):
    if e-s>400: continue
    inner=not any(s<=s2 and e2<=e and (s,e)!=(s2,e2) for s2,e2 in L)
    if not inner: continue
    b=[x[1] for x in I[s:e+1]]; c=collections.Counter(map(st.cls,b)); c['total']=len(b)
    if c['total']<8: continue
    print('%-14s'%f'{s}-{e}'+' '.join('%7d'%c[x] for x in st.C))
